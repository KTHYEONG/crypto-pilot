"""Live per-fill ledger — backtest fills.parquet 동형 기록."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import pandas as pd

from src.common.parquet_io import read_parquet_or_quarantine, write_parquet_atomic
from src.common.paths import DATA_DIR

FILL_REASONS: frozenset[str] = frozenset({"maker_fill", "backstop_taker", "timeout_taker", "residual", "obsolete", "immediate_taker", "orphan_settlement", "recovered_fill", "venue_force_close", "short_guard"})

__all__ = ["FILL_REASONS", "_FILL_COLUMNS", "FillEvent", "append_fills", "default_fills_dir", "load_fills"]

_FILL_COLUMNS = [
    "decision_time",
    "timestamp",
    "symbol",
    "quantity_delta",
    "fill_price",
    "fee_bps",
    "reason",
    "pre_trade_equity",
    "liquidity",
    "mode",
    "run_id",
    "leg_index",
    "client_order_id",
    "decision_mark",
    "sizing_anchor",
    "fill_id",
]


@dataclass(frozen=True, slots=True)
class FillEvent:
    """One venue fill as a row of the live per-fill ledger (backtest ``fills.parquet`` parity).

    ``pre_trade_equity`` is the decision-time sizing equity: the account equity the decision used
    to size its orders, shared by every leg of that decision attempt. The research accumulator
    records the same definition (an evidenced settlement records the equity immediately before
    the settlement). Fills attributed to a synthetic attempt with no sizing decision (cycle
    fallback, ledger resync) carry ``0`` as an explicit "no sizing equity" sentinel, never an
    estimate.
    """

    decision_time: pd.Timestamp
    timestamp: pd.Timestamp
    symbol: str
    quantity_delta: Decimal
    fill_price: Decimal
    fee_bps: float
    reason: str
    pre_trade_equity: Decimal
    liquidity: str
    mode: str
    run_id: str
    leg_index: int
    client_order_id: str
    decision_mark: Decimal | None = None
    sizing_anchor: str = "book_mid"
    fill_id: str | None = None
    """Deterministic identity `journal:<fill_seq>` of the journal fill this row was built from; None only for legacy rows."""


def default_fills_dir() -> Path:
    return DATA_DIR / "state" / "live_fills"


def _event_to_row(ev: FillEvent) -> dict[str, object]:
    if ev.reason not in FILL_REASONS:
        raise ValueError(f"invalid fill reason {ev.reason!r} not in {FILL_REASONS}")
    if ev.liquidity not in {"maker", "taker"}:
        raise ValueError(f"invalid liquidity {ev.liquidity!r}")
    # decision_mark may be None -> NaN via float conversion later
    return {
        "decision_time": pd.Timestamp(ev.decision_time).tz_localize("UTC") if pd.Timestamp(ev.decision_time).tzinfo is None else pd.Timestamp(ev.decision_time).tz_convert("UTC"),
        "timestamp": pd.Timestamp(ev.timestamp).tz_localize("UTC") if pd.Timestamp(ev.timestamp).tzinfo is None else pd.Timestamp(ev.timestamp).tz_convert("UTC"),
        "symbol": str(ev.symbol),
        "quantity_delta": float(ev.quantity_delta),
        "fill_price": float(ev.fill_price),
        "fee_bps": float(ev.fee_bps),
        "reason": str(ev.reason),
        "pre_trade_equity": float(ev.pre_trade_equity),
        "liquidity": str(ev.liquidity),
        "mode": str(ev.mode),
        "run_id": str(ev.run_id),
        "leg_index": int(ev.leg_index),
        "client_order_id": str(ev.client_order_id),
        "decision_mark": float(ev.decision_mark) if ev.decision_mark is not None else float("nan"),
        "sizing_anchor": str(ev.sizing_anchor),
        "fill_id": str(ev.fill_id) if ev.fill_id is not None else None,
    }


def _enforce_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    # datetime typed
    for col in ("decision_time", "timestamp"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True).astype("datetime64[ns, UTC]")
    for col in ("quantity_delta", "fill_price", "fee_bps", "pre_trade_equity", "decision_mark"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    for col in ("leg_index",):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("int64")
    for col in ("symbol", "reason", "liquidity", "mode", "run_id", "client_order_id", "sizing_anchor", "fill_id"):
        if col in df.columns:
            df[col] = df[col].astype("object")
    # ensure column order
    ordered = [c for c in _FILL_COLUMNS if c in df.columns]
    extras = [c for c in df.columns if c not in ordered]
    return df[ordered + extras]


def _fill_id_of(value: object) -> str | None:
    """Stored fill_id as str, or None for legacy rows (None/NaN after a parquet round trip)."""
    return None if value is None or pd.isna(value) else str(value)


def _dedupe_batch(evs: list[FillEvent]) -> list[FillEvent]:
    """Collapse duplicates inside one batch on non-null fill_id (first wins)."""
    seen: set[str] = set()
    kept: list[FillEvent] = []
    for ev in evs:
        if ev.fill_id is None:
            kept.append(ev)
        elif str(ev.fill_id) in seen:
            continue
        else:
            seen.add(str(ev.fill_id))
            kept.append(ev)
    return kept


def append_fills(events: Sequence[FillEvent], fills_dir: Path) -> Path | None:
    """Append fills to monthly ``fills_<YYYYMM>.parquet`` ledgers keyed by fill ``timestamp`` (UTC).

    The per-fill ledger is economic evidence (backtest ``fills.parquet`` parity), so a month is only
    ever extended: each touched month is read, concatenated and atomically replaced; an undecodable
    month is quarantined and restarted from the new fills rather than overwritten. Reasons are
    validated for the whole batch before anything is written. Assumes a single writer process per
    ``fills_dir``.

    Args:
        events: Fills to persist.
        fills_dir: Ledger directory (created if missing).

    Returns:
        The last partition written (months in ascending order), or ``None`` for an empty batch.

    Raises:
        ValueError: A fill carries a reason outside ``FILL_REASONS`` or an invalid liquidity tag.
        Exception: Merge failures and OS-level read/write failures propagate with the existing
            ledger unchanged.

    Rows whose `fill_id` already exists in the target month are skipped, so re-emitting a journal range after a crash is idempotent. Rows without `fill_id` are never deduplicated (legacy).
    """
    if not events:
        return None
    # validate all reasons first (fail fast)
    for ev in events:
        if ev.reason not in FILL_REASONS:
            raise ValueError(f"invalid fill reason {ev.reason!r}")
    fills_dir = Path(fills_dir)
    fills_dir.mkdir(parents=True, exist_ok=True)
    # group by YYYYMM
    buckets: dict[str, list[FillEvent]] = {}
    for ev in events:
        ts = pd.Timestamp(ev.timestamp)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")  # noqa: SIM108
        key = ts.strftime("%Y%m")
        buckets.setdefault(key, []).append(ev)
    last_written: Path | None = None
    for yyyymm, evs in sorted(buckets.items()):
        evs = _dedupe_batch(evs)
        rows = [_event_to_row(ev) for ev in evs]
        df_new = pd.DataFrame(rows)
        df_new = _enforce_dtypes(df_new)
        path = fills_dir / f"fills_{yyyymm}.parquet"
        df_existing = read_parquet_or_quarantine(path, stage="live_fills")
        if df_existing is not None:
            df_existing = _enforce_dtypes(df_existing)
            # 스펙 03 이전 파티션에는 fill_id 컬럼이 없다(전부 레거시 행).
            stored = df_existing["fill_id"].tolist() if "fill_id" in df_existing.columns else []
            known = {fid for fid in map(_fill_id_of, stored) if fid is not None}
            df_new = df_new[[(fid := _fill_id_of(v)) is None or fid not in known for v in df_new["fill_id"].tolist()]]
            if df_new.empty:
                continue
            df_combined = pd.concat([df_existing, df_new], ignore_index=True)
            df_combined = _enforce_dtypes(df_combined)
            write_parquet_atomic(df_combined, path, compression="snappy")
        else:
            write_parquet_atomic(df_new, path, compression="snappy")
        last_written = path
    return last_written


def _empty_fills_frame() -> pd.DataFrame:
    empty = pd.DataFrame({c: [] for c in _FILL_COLUMNS})
    empty["decision_time"] = pd.to_datetime(empty["decision_time"], utc=True).astype("datetime64[ns, UTC]")
    empty["timestamp"] = pd.to_datetime(empty["timestamp"], utc=True).astype("datetime64[ns, UTC]")
    for col in ("quantity_delta", "fill_price", "fee_bps", "pre_trade_equity", "decision_mark"):
        empty[col] = empty[col].astype("float64")
    empty["leg_index"] = empty["leg_index"].astype("int64")
    for col in ("symbol", "reason", "liquidity", "mode", "run_id", "client_order_id", "sizing_anchor", "fill_id"):
        empty[col] = empty[col].astype("object")
    return empty


def load_fills(fills_dir: Path | str | None = None, *, since: pd.Timestamp | None = None) -> pd.DataFrame:
    dir_path = Path(fills_dir) if fills_dir is not None else default_fills_dir()
    if not dir_path.exists():
        return _empty_fills_frame()
    shards = sorted(dir_path.glob("fills_*.parquet"))
    if not shards:
        return _empty_fills_frame()
    frames: list[pd.DataFrame] = []
    for shard in shards:
        try:
            df = pd.read_parquet(shard)
            if not df.empty:
                frames.append(df)
        except Exception:  # noqa: S112, BLE001
            continue
    if not frames:
        return _empty_fills_frame()
    combined = pd.concat(frames, ignore_index=True)
    if "fill_id" not in combined.columns:
        combined["fill_id"] = pd.Series([None] * len(combined), dtype="object")
    combined = _enforce_dtypes(combined)
    # reorder to canonical order
    ordered = [c for c in _FILL_COLUMNS if c in combined.columns]
    extras = [c for c in combined.columns if c not in ordered]
    combined = combined[ordered + extras]
    if since is not None:
        try:
            since_ts = pd.Timestamp(since)
            since_ts = since_ts.tz_localize("UTC") if since_ts.tzinfo is None else since_ts.tz_convert("UTC")
            mask = pd.to_datetime(combined["timestamp"], utc=True) >= since_ts
            combined = combined[mask]
        except Exception:  # noqa: BLE001, S110
            pass
    return combined


_referenced_load_fills = load_fills  # noqa: F841
