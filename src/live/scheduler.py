"""Idempotent daemon scheduling with durable catch-up and bounded retries."""

from __future__ import annotations

import functools
import json
import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from src.common.daemon_stages import BUSY_STAGES
from src.common.durable_io import durable_write_text
from src.common.errors import DataIntegrityError
from src.common.paths import DATA_DIR, FUTURES_DATA_DIR, VENUE_RULES_DIR
from src.live.errors import CausalityViolation, LiveTradingError
from src.live.rest import IP_BAN_RELEASE_MARGIN_S, ip_ban_remaining_s

if TYPE_CHECKING:
    from src.live.data_refresh import RefreshReport
    from src.live.strategy_signal import StrategyStepReport
    from src.market_data.binance.funding_info import FundingIntervalSnapshot
from src.live.alert_outbox import default_dedupe_key
from src.live.alerting import dispatch_alert, drain_alerts
from src.live.audit import AUDIT_LOG_ROOT, prune_old_audit_logs
from src.live.deadman import DeadmanPinger
from src.live.derisk import UNRESOLVED_ORDERS_REASON
from src.live.lifecycle import ShutdownFlag, install_shutdown_handlers  # noqa: F401
from src.live.ml_tilt_alerts import ml_tilt_boundary_alerts
from src.live.runner import CycleReport, cycle_stage_durations, run_shadow_cycle
from src.live.settings import LiveSettings
from src.strategy.ml_tilt_status import read_ml_tilt_train_status
from src.strategy.targets import FLOW_MOM_TOP20

logger = logging.getLogger("LiveScheduler")
#: 대기 중 sleep_fn 호출 간격 상한(초). 종료 시그널 처리 지연과 테스트 대기 횟수를 bound한다.
DAEMON_POLL_INTERVAL_SECONDS: float = 300.0
# stale_after_s(2700초/45분)보다 한참 짧게 잡아, 스케줄러 지연이 겹쳐도 여유가 크다.
DAEMON_HEARTBEAT_PULSE_INTERVAL_SECONDS: float = 120.0
_HEARTBEAT_PULSE_JOIN_TIMEOUT_S: float = 10.0
#: strategy 신호 공개 시각이며, 공식 메이커 원장의 제출봉과 같은 기준이다.
DECISION_RELEASE_OFFSET: pd.Timedelta = pd.Timedelta(hours=FLOW_MOM_TOP20.release_hour_utc)
DAEMON_RETRY_BACKOFF_SECONDS: tuple[float, ...] = (300.0, 600.0, 1200.0, 2400.0)
DAEMON_COLD_UNIVERSE_EXIT_CODE: int = 3
#: Maximum signal-step duration assumed for the liveness ``expected_by`` deadline.
SIGNAL_STEP_TIMEOUT_S: float = 900.0
_STATE_KEY = "last_processed_decision_time"


@dataclass(frozen=True, slots=True)
class DaemonState:
    last_processed_decision_time: pd.Timestamp | None
    pending_decision_time: pd.Timestamp | None = None
    attempts: int = 0


def _utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def _as_utc(timestamp: pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(timestamp)
    if ts.tzinfo is None:
        raise ValueError("timestamp must be tz-aware UTC")
    return ts.tz_convert("UTC")


def next_decision_time(last_processed: pd.Timestamp | None, now: pd.Timestamp) -> pd.Timestamp:
    """다음 목표 decision_time(항상 00:00 UTC 격자). last_processed와 무관하게 순차 진행."""
    now_utc = _as_utc(now)
    if last_processed is None:
        return now_utc.normalize()
    return (_as_utc(last_processed) + pd.Timedelta(days=1)).normalize()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    durable_write_text(path, text)


def _load_daemon_state(state_path: Path) -> DaemonState:
    if not state_path.exists():
        return DaemonState(last_processed_decision_time=None, pending_decision_time=None, attempts=0)
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DataIntegrityError(f"daemon state file corrupt: {state_path}") from exc
    if not isinstance(raw, dict) or _STATE_KEY not in raw:
        raise DataIntegrityError(f"daemon state file missing key {_STATE_KEY}: {state_path}")
    try:
        last_ts = pd.Timestamp(raw[_STATE_KEY]) if raw[_STATE_KEY] is not None else None
    except (ValueError, TypeError) as exc:
        raise DataIntegrityError(f"daemon state file corrupt: {state_path}") from exc
    if last_ts is not None and last_ts.tzinfo is None:
        raise DataIntegrityError("daemon state timestamp must be tz-aware UTC")
    # legacy schema: only last_processed key
    if "pending_decision_time" not in raw and "attempts" not in raw:
        return DaemonState(last_processed_decision_time=last_ts, pending_decision_time=None, attempts=0)
    # new schema
    pending_raw = raw.get("pending_decision_time")
    try:
        pending_ts = pd.Timestamp(pending_raw) if pending_raw is not None else None
    except (ValueError, TypeError) as exc:
        raise DataIntegrityError(f"daemon state file corrupt: {state_path}") from exc
    if pending_ts is not None and pending_ts.tzinfo is None:
        raise DataIntegrityError("daemon state timestamp must be tz-aware UTC")
    attempts_raw = raw.get("attempts", 0)
    try:
        attempts = int(attempts_raw)
    except Exception as exc:
        raise DataIntegrityError(f"daemon state file corrupt: {state_path}") from exc
    return DaemonState(last_processed_decision_time=last_ts, pending_decision_time=pending_ts, attempts=attempts)


def _save_daemon_state(state_path: Path, state: DaemonState) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        _STATE_KEY: _as_utc(state.last_processed_decision_time).isoformat() if state.last_processed_decision_time is not None else None,
        "pending_decision_time": _as_utc(state.pending_decision_time).isoformat() if state.pending_decision_time is not None else None,
        "attempts": int(state.attempts),
    }
    _atomic_write_text(state_path, json.dumps(payload))


def write_heartbeat(path: Path, *, decision_time: pd.Timestamp, status: str, attempts: int, consecutive_halts: int, now: pd.Timestamp, stage: str = "idle", detail: str = "", expected_by: pd.Timestamp | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if expected_by is not None:
        expected_iso: str | None = _as_utc(expected_by).isoformat()
    else:
        expected_iso = None
    payload = {
        "ts": _as_utc(now).isoformat(),
        "decision_time": _as_utc(decision_time).isoformat(),
        "status": str(status),
        "attempts": int(attempts),
        "consecutive_halts": int(consecutive_halts),
        "stage": str(stage),
        "detail": str(detail),
        "expected_by": expected_iso,
    }
    _atomic_write_text(path, json.dumps(payload, sort_keys=True))


def _restore_consecutive_halts(heartbeat_path: Path) -> int:
    if not heartbeat_path.exists():
        return 0
    try:
        raw = json.loads(heartbeat_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        logger.warning("[SYS] heartbeat unreadable; consecutive_halts starts at 0 path=%s", heartbeat_path)
        return 0
    if not isinstance(raw, dict) or raw.get("status") == "COMPLETE":
        return 0
    try:
        return max(0, int(raw.get("consecutive_halts", 0)))
    except (TypeError, ValueError):
        return 0


def _resolve_heartbeat_path(settings: LiveSettings) -> Path:
    if settings.heartbeat_path:
        return Path(settings.heartbeat_path)
    return DATA_DIR / "state" / "live_daemon_heartbeat.json"


NON_CRYPTO_SYMBOLS_PATH: Path = DATA_DIR / "state" / "non_crypto_symbols.json"


def _state_corrupt_dedupe_key(state_path: Path, now: pd.Timestamp) -> str:
    """Return the persistent dedupe key for a corrupt daemon state file."""
    try:
        mtime = f"{state_path.stat().st_mtime_ns}"
    except OSError:
        mtime = _as_utc(now).date().isoformat()
    return f"state_corrupt:{state_path.name}:{mtime}"


def _required_symbols(settings: LiveSettings, weights_path: Path) -> set[str]:
    """Union of nonzero ledger positions and nonzero columns of the last deployed weight row.

    Both sources are read-only. A missing file contributes nothing; a corrupt file raises.
    """
    from src.live.deployed_weights import load_weights_frame
    from src.live.ledger import default_ledger_path, load_ledger

    required: set[str] = set()
    ledger_path = settings.resolved_ledger_path(default_ledger_path)
    if ledger_path.exists():
        for symbol, qty in load_ledger(ledger_path).positions.items():
            if qty != 0:
                required.add(str(symbol))
    frame = load_weights_frame(Path(weights_path), artifact_key=settings.artifact_key)
    if not frame.empty:
        last = frame.sort_index().iloc[-1]
        for symbol in frame.columns:
            try:
                value = float(last[symbol])
            except (TypeError, ValueError):
                continue
            if value != 0.0 and not pd.isna(value):
                required.add(str(symbol))
    return required


FUNDING_INTERVAL_SNAPSHOT_DIR: Path = DATA_DIR / "state" / "funding_interval"


def _capture_funding_intervals() -> FundingIntervalSnapshot | None:
    """Venue-attested funding cadence persisted for audit; None (inference fallback) on any failure."""
    from src.market_data.binance.funding_info import fetch_funding_info, write_funding_interval_snapshot

    try:
        snapshot = fetch_funding_info()
        write_funding_interval_snapshot(snapshot, FUNDING_INTERVAL_SNAPSHOT_DIR)
    except (RuntimeError, DataIntegrityError, OSError) as exc:
        logger.warning("[DATA] stage=funding_info status=UNAVAILABLE fallback=inference error=%r", exc)
        return None
    return snapshot


def _default_data_refresh(
    settings: LiveSettings, weights_path: Path, decision_time: pd.Timestamp,
) -> RefreshReport:
    import urllib.request

    from src.core.params import LIVE_SIGNAL_WARMUP_DAYS
    from src.live.data_refresh import (
        EXCHANGE_INFO_TIMEOUT_S,
        build_refresh_universe,
        listed_crypto_perpetuals,
        refresh_live_market_data,
    )
    from src.live.venue_listing import (
        latest_venue_listing_or_none,
        parse_venue_listing,
        write_venue_listing_snapshot,
    )
    from src.market_data.binance.venue_rules import EXCHANGE_INFO_URL

    with urllib.request.urlopen(EXCHANGE_INFO_URL, timeout=EXCHANGE_INFO_TIMEOUT_S) as resp:  # noqa: S310
        payload = json.loads(resp.read())
    _crypto, non_crypto = listed_crypto_perpetuals(payload)
    _atomic_write_text(
        NON_CRYPTO_SYMBOLS_PATH,
        json.dumps({"captured_at": _utc_now().isoformat(), "symbols": sorted(non_crypto)}, sort_keys=True),
    )
    listing_root = DATA_DIR / "state" / "venue_listing"
    previous = latest_venue_listing_or_none(listing_root)
    listing = parse_venue_listing(
        payload,
        captured_at=_utc_now(),
        previous=previous,
        announcement_horizon=pd.Timedelta(days=settings.delisting_announcement_horizon_days),
    )
    write_venue_listing_snapshot(listing, listing_root, slot_day=decision_time)
    required = _required_symbols(settings, weights_path)
    universe = build_refresh_universe(listing, required_symbols=required, non_crypto=non_crypto, now=_utc_now())
    if universe.unlisted_required:
        logger.error("[DATA] stage=refresh_universe unlisted_required=%s", ",".join(universe.unlisted_required))
    fetch_set = sorted({*universe.trading, *universe.tracked_pending, *universe.tracked_settled})
    funding_intervals = _capture_funding_intervals()
    return refresh_live_market_data(
        FUTURES_DATA_DIR,
        now=_utc_now(),
        lookback_days=settings.refresh_lookback_days,
        max_workers=settings.refresh_max_workers,
        deadline_s=settings.refresh_deadline_s,
        min_symbols=settings.min_universe_symbols,
        max_fail_fraction=settings.refresh_max_fail_fraction,
        symbols=fetch_set,
        klines_only_symbols=frozenset(universe.tracked_settled),
        seed_lookback_days=LIVE_SIGNAL_WARMUP_DAYS + 30,
        required_symbols=frozenset(required) & set(fetch_set),
        funding_intervals=funding_intervals,
    )


def _default_funding_prefetch(
    settings: LiveSettings, weights_path: Path, decision_time: pd.Timestamp,
) -> Any:
    """Best-effort funding prefetch for ``decision_time``; never raises."""
    from src.live.data_refresh import build_refresh_universe, refresh_funding_tails
    from src.live.venue_listing import latest_venue_listing_or_none

    listing_root = DATA_DIR / "state" / "venue_listing"
    previous = latest_venue_listing_or_none(listing_root)
    if previous is None:
        return None
    try:
        raw = json.loads(NON_CRYPTO_SYMBOLS_PATH.read_text(encoding="utf-8"))
        symbols_raw = raw.get("symbols")
        non_crypto = frozenset(str(s) for s in symbols_raw) if isinstance(symbols_raw, list) else frozenset()
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        non_crypto = frozenset()
    required = _required_symbols(settings, weights_path)
    universe = build_refresh_universe(
        previous, required_symbols=required, non_crypto=non_crypto, now=_utc_now(),
    )
    fetch_set = sorted({*universe.trading, *universe.tracked_pending})
    funding_intervals = _capture_funding_intervals()
    report = refresh_funding_tails(
        FUTURES_DATA_DIR,
        now=_utc_now(),
        lookback_days=settings.refresh_lookback_days,
        symbols=fetch_set,
        deadline_s=settings.refresh_deadline_s,
        max_workers=settings.refresh_max_workers,
        funding_intervals=funding_intervals,
    )
    logger.info(
        "[DATA] stage=funding_prefetch total=%d fetched=%d fresh=%d failed=%d elapsed_s=%.1f",
        report.total, report.fetched, report.fresh, report.failed, report.elapsed_s,
    )
    return report


def _default_venue_capture(settings: LiveSettings, decision_time: pd.Timestamp) -> str:
    """Best-effort venue rule snapshot for ``decision_time``'s slot; failures never stop the cycle.

    The slot is keyed by the decision day so a catch-up cycle after midnight does not consume the next
    decision day's slot. An existing slot (an earlier attempt for the same decision) is reused without
    a signed API call. Returns ``"captured"``, ``"already_captured"`` or ``"failed"``.
    """
    try:
        from src.market_data.binance.venue_rules import (
            fetch_venue_rules,
            venue_rule_snapshot_exists,
            write_venue_rule_snapshot,
        )

        slot = _as_utc(decision_time).strftime("%Y%m%d")
        if venue_rule_snapshot_exists(VENUE_RULES_DIR, slot):
            logger.info("[DATA] stage=venue_capture status=ALREADY_CAPTURED slot=%s", slot)
            return "already_captured"
        key = settings.api_key.get_secret_value() if settings.api_key is not None else None
        secret = settings.api_secret.get_secret_value() if settings.api_secret is not None else None
        snapshot = fetch_venue_rules(
            api_key=key, api_secret=secret,
            max_rejected_fraction=settings.venue_rules_max_rejected_fraction,
        )
        write_venue_rule_snapshot(snapshot, VENUE_RULES_DIR, slot_day=decision_time)
        return "captured"
    except Exception as exc:  # noqa: BLE001
        logger.warning("[DATA] stage=venue_capture status=FAILED error=%s", exc)
        return "failed"


def _default_strategy_step(target: pd.Timestamp, settings: LiveSettings, weights_path: Path) -> StrategyStepReport:
    from src.live.ledger import default_ledger_path
    from src.live.runner import _assert_run_manifest_compatible, fetch_live_account_equity
    from src.live.strategy_signal import run_strategy_signal_step

    # The signal step appends forward unit returns and weight rows to the run; a run recorded under a
    # different book (e.g. another ML model set) must be refused before anything is written.
    _assert_run_manifest_compatible(settings)

    try:
        raw = json.loads(NON_CRYPTO_SYMBOLS_PATH.read_text(encoding="utf-8"))
        symbols_raw = raw.get("symbols")
        if not isinstance(raw, dict) or not isinstance(symbols_raw, list):
            raise DataIntegrityError(f"non-crypto symbols file malformed: {NON_CRYPTO_SYMBOLS_PATH}")
        non_crypto = frozenset(str(s) for s in symbols_raw)
    except FileNotFoundError as exc:
        raise DataIntegrityError(f"non-crypto symbols file missing: {NON_CRYPTO_SYMBOLS_PATH}") from exc
    except json.JSONDecodeError as exc:
        raise DataIntegrityError(f"non-crypto symbols file corrupt: {NON_CRYPTO_SYMBOLS_PATH}") from exc
    from src.strategy.risk_overlays import VolAwareClipConfig  # noqa: PLC0415

    overlay = None if settings.vol_aware_clip_ref is None else VolAwareClipConfig(sigma_ref_annual=settings.vol_aware_clip_ref)
    return run_strategy_signal_step(
        target,
        now=_utc_now(),
        data_root=FUTURES_DATA_DIR,
        weights_path=Path(weights_path),
        unit_bootstrap_path=Path(settings.unit_bootstrap_path),
        unit_forward_path=Path(weights_path).parent / "frozen_unit_forward.parquet",
        venue_rules_dir=VENUE_RULES_DIR,
        fallback_venue_path=Path(settings.venue_fallback_path),
        ledger_path=settings.resolved_ledger_path(default_ledger_path),
        seed_equity_usdt=settings.notional_equity_usdt,
        account_equity_usdt=None if settings.mode.suppresses_mutations else fetch_live_account_equity(settings, _utc_now()),
        non_crypto=non_crypto,
        artifact_key=settings.artifact_key,
        listing_root=DATA_DIR / "state" / "venue_listing",
        delisting_block_lead=pd.Timedelta(hours=settings.delisting_block_lead_hours),
        listing_max_age=pd.Timedelta(hours=settings.venue_listing_snapshot_max_age_hours),
        settlement_min_flat_bars=settings.delisting_settlement_min_flat_bars,
        settlement_price_rtol=settings.delisting_settlement_price_rtol,
        decision_bar_max_missing_fraction=settings.refresh_decision_bar_max_missing_fraction,
        venue_max_age=pd.Timedelta(days=settings.venue_rules_max_age_days),
        ml_tilt_model_dir=Path(settings.ml_tilt_model_dir) if settings.ml_tilt_model_dir else None,
        vol_aware_clip=overlay,
        kelly_mean_haircut=settings.kelly_mean_haircut,
    )


def _default_data_prune() -> None:
    """Disk hygiene: age out market data + orderbook. check=False -- never disturbs the cycle."""
    subprocess.run(
        [sys.executable, "-m", "src.cli.main", "data", "prune-live-data"],
        check=False,
        timeout=600,
    )


_FOLLOWER_REFRESH_STAGES = frozenset({"signal", "execute"})
_FOLLOWER_FINISHED_STATUSES = frozenset({"COMPLETE", "DEGRADED"})
_FOLLOWER_BLOCKED_STATUSES = frozenset({"HALT", "INTERRUPTED"})


def _primary_refresh_finished(raw: dict[str, Any] | None, target: pd.Timestamp) -> bool:
    """True when the primary heartbeat shows its refresh for ``target`` finished, or the primary moved past it."""
    if raw is None:
        return False
    try:
        primary_day = _as_utc(pd.Timestamp(raw["decision_time"]))
    except (KeyError, TypeError, ValueError):
        return False
    if primary_day > target:
        return True
    if primary_day < target:
        return False
    status = str(raw.get("status", ""))
    if status in _FOLLOWER_BLOCKED_STATUSES:
        return False
    return str(raw.get("stage", "")) in _FOLLOWER_REFRESH_STAGES or status in _FOLLOWER_FINISHED_STATUSES


def _await_primary_refresh(
    settings: LiveSettings,
    target: pd.Timestamp,
    *,
    sleep_fn: Callable[[float], object] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> None:
    """Block until the primary's heartbeat shows its refresh for ``target`` is done; read-only.

    Raises DataIntegrityError when ``follower_wait_max_s`` elapses first, which the caller's refresh
    failure path handles like any other refresh error.
    """
    assert settings.primary_heartbeat_path is not None, "follower settings validator requires primary_heartbeat_path"
    primary = Path(settings.primary_heartbeat_path)
    deadline = monotonic_fn() + settings.follower_wait_max_s
    while not _primary_refresh_finished(_read_heartbeat(primary), target):
        if monotonic_fn() >= deadline:
            raise DataIntegrityError(
                f"primary refresh not finished for decision_time={_as_utc(target).isoformat()}"
                f" within {settings.follower_wait_max_s:.0f}s"
            )
        sleep_fn(settings.follower_poll_s)
    logger.info("[SYS] stage=await_primary_refresh status=READY decision_time=%s", _as_utc(target).isoformat())


def _follower_skip(stage: str, *_args: object) -> None:
    logger.info("[SYS] stage=%s skipped role=follower", stage)


def _resolve_prune_fn(settings: LiveSettings, prune_fn: Callable[[], None] | None) -> Callable[[], None]:
    if prune_fn is not None:
        return prune_fn
    if settings.daemon_role == "follower":
        return functools.partial(_follower_skip, "data_prune")
    return _default_data_prune


def _daemon_alert(
    settings: LiveSettings,
    *,
    event: str,
    detail: str,
    decision_time: pd.Timestamp | None,
    now: pd.Timestamp,
    dedupe_key: str | None = None,
) -> bool:
    key = dedupe_key if dedupe_key is not None else default_dedupe_key(event, decision_time)
    return bool(
        dispatch_alert(settings, event=event, detail=detail, decision_time=decision_time, dedupe_key=key, now=now)
    )


def _read_heartbeat(path: Path) -> dict[str, Any] | None:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    return raw


def _touch_heartbeat(path: Path, now: pd.Timestamp, expected_by: pd.Timestamp | None = None) -> dict[str, Any] | None:
    """Refresh ``ts`` (and ``expected_by`` when given) of an existing heartbeat.

    Returns the rewritten payload, or None when there is no readable heartbeat or the write failed.
    """
    raw = _read_heartbeat(path)
    if raw is None:
        return None
    # 대기 중 생존 틱: 상태 전이는 건드리지 않되, 다음 행동 예정 시각은 대기 목표로 갱신한다.
    # 갱신하지 않으면 사이클 직후 기록된 짧은 기한이 만료되어 liveness 검사가 가짜 overrun을 낸다.
    raw["ts"] = _as_utc(now).isoformat()
    if expected_by is not None:
        raw["expected_by"] = _as_utc(expected_by).isoformat()
    try:
        _atomic_write_text(Path(path), json.dumps(raw, sort_keys=True))
    except OSError as exc:
        logger.warning("[SYS] heartbeat touch failed path=%s error=%s", path, exc)
        return None
    return raw


def _int_or_zero(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _ban_aware_backoff(table_backoff_s: float, now_epoch: float) -> float:
    """Extend the table backoff past the IP-ban release plus margin."""
    remaining = float(ip_ban_remaining_s(now_epoch))
    if remaining > 0:
        return max(float(table_backoff_s), remaining + IP_BAN_RELEASE_MARGIN_S)
    return float(table_backoff_s)


def _halt_streak_alert_due(consecutive_halts: int, streak: int) -> bool:
    """True at streak multiples whose quotient is a power of two (streak 2 fires at 2, 4, 8, 16, ...)."""
    if consecutive_halts < streak or consecutive_halts % streak != 0:
        return False
    quotient = consecutive_halts // streak
    return quotient & (quotient - 1) == 0


def _retry_or_skip(
    settings: LiveSettings,
    *,
    state_path: Path,
    last_processed: pd.Timestamp | None,
    target: pd.Timestamp,
    attempts: int,
    failure_cause: str,
    now_fn: Callable[[], pd.Timestamp],
    wait: Callable[[float, pd.Timestamp | None], None],
    shutdown: ShutdownFlag | None,
) -> bool:
    """Persist one failed attempt and wait its backoff; the staleness deadline at loop top abandons the day."""
    new_attempts = attempts + 1
    _save_daemon_state(
        state_path,
        DaemonState(
            last_processed_decision_time=last_processed,
            pending_decision_time=target,
            attempts=new_attempts,
        ),
    )
    backoff = DAEMON_RETRY_BACKOFF_SECONDS[
        min(new_attempts - 1, len(DAEMON_RETRY_BACKOFF_SECONDS) - 1)
    ]
    backoff = _ban_aware_backoff(backoff, now_fn().timestamp())
    remaining_backoff = backoff
    backoff_end = now_fn() + pd.Timedelta(seconds=backoff)
    while remaining_backoff > 0:
        if shutdown is not None and shutdown.requested:
            return True
        step = min(remaining_backoff, DAEMON_POLL_INTERVAL_SECONDS)
        wait(step, backoff_end)
        if shutdown is not None and shutdown.requested:
            return True
        remaining_backoff -= step
    return bool(shutdown is not None and shutdown.requested)


def _handle_interrupted_stage(settings: LiveSettings, heartbeat_path: Path, now: pd.Timestamp) -> None:
    raw = _read_heartbeat(heartbeat_path)
    if raw is None or raw.get("stage") not in BUSY_STAGES:
        return
    stage = str(raw["stage"])
    detail = f"stage={stage} decision_time={raw.get('decision_time')} heartbeat_ts={raw.get('ts')}"
    logger.warning("[SYS] cycle interrupted %s", detail)
    _daemon_alert(
        settings,
        event="cycle_interrupted",
        detail=detail,
        decision_time=None,
        now=now,
        dedupe_key=f"cycle_interrupted:{raw.get('decision_time')}:{stage}:{raw.get('ts')}",
    )
    try:
        decision_time = pd.Timestamp(raw["decision_time"])
        if decision_time.tzinfo is None:
            raise ValueError("naive decision_time")
    except (KeyError, ValueError, TypeError):
        # 깨진 시각은 오늘 날짜로 복구
        decision_time = _as_utc(now).normalize()
    attempts = _int_or_zero(raw.get("attempts", 0))
    consecutive_halts = _int_or_zero(raw.get("consecutive_halts", 0))
    try:
        write_heartbeat(heartbeat_path, decision_time=decision_time, status="INTERRUPTED", attempts=attempts, consecutive_halts=consecutive_halts, now=now, stage="idle", detail=f"interrupted stage={stage}")
    except OSError:
        logger.exception("[SYS] heartbeat write failed")


def _refresh_note(report: Any, err: BaseException | None) -> str:
    if err is not None:
        return f"refresh=error:{type(err).__name__}"
    if report is None or not hasattr(report, "failed"):
        return "refresh=n/a"
    return f"refresh fresh={getattr(report, 'fresh', 'n/a')} refreshed={getattr(report, 'refreshed', 'n/a')} failed={report.failed}/{getattr(report, 'total', 'n/a')} staleness_h={float(getattr(report, 'staleness_hours', float('nan'))):.1f}"


def _sizing_note(strategy_report: Any) -> str:
    if strategy_report is None:
        return ""
    try:
        exposure = float(strategy_report.exposure)
        equity = float(strategy_report.equity_usdt)
        unit_obs = int(strategy_report.unit_observations)
    except (TypeError, ValueError, AttributeError):
        return ""
    return f" exposure={exposure:.4f} equity_usdt={equity:.2f} unit_observations={unit_obs}"


def _run_heartbeat_pulse(
    stop: threading.Event,
    *,
    heartbeat_path: Path,
    decision_time: pd.Timestamp,
    attempts: int,
    consecutive_halts: int,
    interval_s: float = DAEMON_HEARTBEAT_PULSE_INTERVAL_SECONDS,
    stage: str = "execute",
    expected_by: pd.Timestamp | None = None,
    settings: LiveSettings | None = None,
    pinger: DeadmanPinger | None = None,
    ping_failing: bool = False,
) -> None:
    """Keep the heartbeat fresh while a long blocking stage runs.

    Runs in a background thread started just before the blocking call and stopped in its
    ``finally``. Writes ``status="RUNNING"`` at ``interval_s`` using the real
    UTC wall clock (never an injected/test clock -- the deploy gate reads this file from a
    separate process, so freshness must reflect actual elapsed time, and a fake clock shared
    across threads would race). One write failure is logged and never stops the loop; the pulse
    is a liveness signal only and must never affect the trading cycle's outcome.
    """
    while True:
        if stop.wait(timeout=interval_s):
            return
        try:
            tick = pd.Timestamp.now(tz="UTC")
            write_heartbeat(
                heartbeat_path,
                decision_time=decision_time,
                status="RUNNING",
                attempts=attempts,
                consecutive_halts=consecutive_halts,
                now=tick,
                stage=stage,
                expected_by=expected_by,
            )
            if settings is not None:
                try:
                    drain_alerts(settings, now=tick, blocking=False)
                except Exception:  # noqa: BLE001
                    logger.exception("[SYS] heartbeat pulse drain failed")
            if pinger is not None:
                try:
                    pinger.maybe_ping(now=tick, failing=ping_failing)
                except Exception:  # noqa: BLE001
                    logger.exception("[SYS] heartbeat pulse deadman ping failed")
        except Exception:  # noqa: BLE001
            logger.exception("[SYS] heartbeat pulse write failed")


def _log_stage_elapsed(stage: str, target: pd.Timestamp, started: float) -> None:
    elapsed_s = time.monotonic() - started
    logger.info("[SYS] stage=%s decision_time=%s elapsed_s=%.1f", stage, _as_utc(target).isoformat(), elapsed_s)


def _default_expected_by(
    settings: LiveSettings, stage: str, now: pd.Timestamp, wait_until: pd.Timestamp | None
) -> pd.Timestamp:
    """Return the liveness deadline for a heartbeat of ``stage``."""
    grace = float(settings.liveness_stage_grace_s)
    tick = _as_utc(now)
    if stage == "refresh":
        return tick + pd.Timedelta(seconds=float(settings.refresh_deadline_s) + grace)
    if stage == "signal":
        return tick + pd.Timedelta(seconds=SIGNAL_STEP_TIMEOUT_S + grace)
    if stage == "execute":
        return tick + pd.Timedelta(seconds=float(settings.liveness_execute_budget_s) + grace)
    base = _as_utc(wait_until) if wait_until is not None else tick + pd.Timedelta(seconds=DAEMON_POLL_INTERVAL_SECONDS)
    return base + pd.Timedelta(seconds=grace)


@dataclass(slots=True)
class _PrefetchSlot:
    """One best-effort pre-release step, run at most once per decision target."""

    label: str
    enabled: bool
    fn: Callable[[pd.Timestamp], Any]
    done_for: pd.Timestamp | None = None

    def pending(self, target: pd.Timestamp) -> bool:
        return self.enabled and self.done_for != target


def _run_due_prefetches(
    slots: Sequence[tuple[_PrefetchSlot, pd.Timestamp]],
    target: pd.Timestamp,
    now_fn: Callable[[], pd.Timestamp],
    run: Callable[[Callable[[], Any]], Any],
) -> None:
    for slot, due_at in slots:
        if slot.pending(target) and now_fn() >= due_at:
            slot.done_for = target
            try:
                run(functools.partial(slot.fn, target))
            except Exception:  # noqa: BLE001 - a prefetch never blocks the cycle
                logger.exception("[SYS] %s prefetch failed decision_time=%s", slot.label, target)


def _prefetch_wait_cap(
    slots: Sequence[tuple[_PrefetchSlot, pd.Timestamp]], target: pd.Timestamp, tick: pd.Timestamp, wait_s: float,
) -> float:
    for slot, due_at in slots:
        if slot.pending(target):
            wait_s = min(wait_s, max(0.0, (due_at - tick).total_seconds()))
    return wait_s


def _run_idle_until(
    run_with_pulse: Callable[[str, pd.Timestamp | None, Callable[[], Any]], Any],
    settings: LiveSettings,
    now_fn: Callable[[], pd.Timestamp],
    until: pd.Timestamp,
    fn: Callable[[], Any],
) -> Any:
    return run_with_pulse("idle", _default_expected_by(settings, "idle", now_fn(), until), fn)


def default_step_fns(settings: LiveSettings, weights_path: Path) -> dict[str, Callable[[pd.Timestamp], Any]]:
    """Bind the production step functions so each takes only the decision time.

    A follower waits on the primary's refresh and skips every shared writer (venue, prefetch, prune).

    ``run_daemon`` invokes every step as ``fn(target)``. The decision time must therefore land on
    the parameter named for it: binding ``settings``/``weights_path`` by keyword to a function
    whose first positional parameter is ``settings`` makes the positional ``target`` collide with
    it ("got multiple values for argument 'settings'"), which HALTed every attempt of a day. Tests
    inject fakes for these steps, so this binding is the only place the real signatures meet the
    call convention and is verified directly.
    """
    signal = functools.partial(_default_strategy_step, settings=settings, weights_path=weights_path)
    if settings.daemon_role == "follower":
        return {
            "signal": signal,
            "refresh": functools.partial(_await_primary_refresh, settings),
            "venue": functools.partial(_follower_skip, "venue_capture"),
            "prefetch": functools.partial(_follower_skip, "funding_prefetch"),
        }
    return {
        "signal": signal,
        "refresh": functools.partial(_default_data_refresh, settings, weights_path),
        "venue": functools.partial(_default_venue_capture, settings),
        "prefetch": functools.partial(_default_funding_prefetch, settings, weights_path),
    }


def _run_cycle_at(
    settings: LiveSettings,
    decision_time: pd.Timestamp,
    weights_path: Path,
    now_fn: Callable[[], pd.Timestamp],
    shutdown: ShutdownFlag | None,
) -> CycleReport:
    """Run one shadow cycle, reading the clock only when the pulsed stage starts.

    Bound via ``functools.partial`` so the loop's decision time is captured per iteration; ``shutdown``
    is forwarded only when present so cycle doubles without that parameter keep working.
    """
    if shutdown is None:
        return run_shadow_cycle(settings, decision_time, weights_path, now=now_fn())
    return run_shadow_cycle(settings, decision_time, weights_path, now=now_fn(), shutdown=shutdown)


def _run_startup_gates(settings: LiveSettings) -> None:
    """Fail loud before any venue call when a start gate refuses the daemon."""
    from src.live.preflight import release_gate_check, strategy_store_check, tax_collection_check
    from src.live.tax_ledger import resolve_tax_ledger_dir

    tax_check = tax_collection_check(settings, resolve_tax_ledger_dir(settings))
    if not tax_check.passed:
        logger.critical("[RISK] daemon_refused reason=tax_collection_disabled mode=%s detail=%s", settings.mode.value, tax_check.detail)
        raise LiveTradingError(f"daemon refused to start: {tax_check.detail}")
    if tax_check.detail.startswith("WARNING:"):
        logger.warning("[RISK] %s", tax_check.detail)
    store_check = strategy_store_check()
    if not store_check.passed:
        logger.critical("[RISK] daemon_refused reason=strategy_store mode=%s detail=%s", settings.mode.value, store_check.detail)
        raise LiveTradingError(f"daemon refused to start: {store_check.detail}")
    release_check = release_gate_check(settings)
    if not release_check.passed:
        logger.critical("[RISK] daemon_refused reason=release_gate mode=%s detail=%s", settings.mode.value, release_check.detail)
        raise LiveTradingError(f"daemon refused to start: {release_check.detail}")


def run_daemon(
    settings: LiveSettings,
    weights_path: Path,
    state_path: Path,
    *,
    sleep_fn: Callable[[float], None] | None = None,
    now_fn: Callable[[], pd.Timestamp] = _utc_now,
    max_iterations: int | None = None,
    shutdown: ShutdownFlag | None = None,
    refresh_fn: Callable[[pd.Timestamp], Any] | None = None,
    signal_step_fn: Callable[[pd.Timestamp], Any] | None = None,
    prune_fn: Callable[[], None] | None = None,
    venue_fn: Callable[[pd.Timestamp], Any] | None = None,
    prefetch_fn: Callable[[pd.Timestamp], Any] | None = None,
) -> None:
    """Merged autonomous loop: venue snapshot + data refresh + strategy step + execution.

    ``refresh_fn`` / ``signal_step_fn`` / ``venue_fn`` / ``prefetch_fn``
    default to the live wiring and are injected only by
    tests -- there is no path-sniffing test detection.
    """
    _run_startup_gates(settings)
    defaults = default_step_fns(settings, weights_path)
    if signal_step_fn is None:
        signal_step_fn = defaults["signal"]
    if refresh_fn is None:
        refresh_fn = defaults["refresh"]
    refresh_step: Callable[[pd.Timestamp], Any] = refresh_fn
    if venue_fn is None:
        venue_fn = defaults["venue"]
    if prefetch_fn is None:
        prefetch_fn = defaults["prefetch"]
    prune_fn = _resolve_prune_fn(settings, prune_fn)
    iteration = 0
    wait_fn: Callable[[float], object] = sleep_fn if sleep_fn is not None else (shutdown.wait if shutdown is not None else time.sleep)
    heartbeat_path = _resolve_heartbeat_path(settings)
    pinger = DeadmanPinger(
        url=settings.deadman_ping_url,
        interval_s=float(settings.deadman_ping_interval_s),
        timeout_s=float(settings.deadman_ping_timeout_s),
    )
    pinger_lock = threading.Lock()

    def _ping(status: str, tick: pd.Timestamp) -> None:
        try:
            with pinger_lock:
                pinger.maybe_ping(now=tick, failing=(status == "HALT"))
        except Exception:  # noqa: BLE001
            logger.exception("[SYS] deadman ping failed")

    def _wait(seconds: float, until: pd.Timestamp | None = None) -> None:
        wait_fn(seconds)
        tick = now_fn()
        next_action = _as_utc(until) if until is not None else tick + pd.Timedelta(seconds=DAEMON_POLL_INTERVAL_SECONDS)
        next_action = max(next_action, tick)
        touched = _touch_heartbeat(heartbeat_path, tick, _default_expected_by(settings, "idle", tick, next_action))
        if touched is not None:
            _ping(str(touched.get("status", "")), tick)
        try:
            drain_alerts(settings, now=tick, blocking=False)
        except Exception:  # noqa: BLE001
            logger.exception("[SYS] alert drain failed")

    def _beat(status: str, stage: str, detail: str = '', *, expected_by: pd.Timestamp) -> None:
        try:
            tick = now_fn()
            write_heartbeat(heartbeat_path, decision_time=target, status=status, attempts=attempts, consecutive_halts=consecutive_halts, now=tick, stage=stage, detail=detail, expected_by=expected_by)
            _ping(status, tick)
        except Exception:
            logger.exception("[SYS] heartbeat write failed")

    def _run_with_pulse(stage: str, expected: pd.Timestamp | None, fn: Callable[[], Any]) -> Any:
        stop = threading.Event()
        thread = threading.Thread(
            target=_run_heartbeat_pulse,
            kwargs={
                "stop": stop,
                "heartbeat_path": heartbeat_path,
                "decision_time": target,
                "attempts": attempts,
                "consecutive_halts": consecutive_halts,
                "stage": stage,
                "expected_by": expected,
                "settings": settings,
                "pinger": pinger,
            },
            name="live-heartbeat-pulse",
            daemon=True,
        )
        thread.start()
        try:
            return fn()
        finally:
            stop.set()
            thread.join(timeout=_HEARTBEAT_PULSE_JOIN_TIMEOUT_S)
            if thread.is_alive():
                logger.warning("[SYS] heartbeat pulse thread still alive decision_time=%s", target)
    consecutive_halts = _restore_consecutive_halts(heartbeat_path)
    buffer_td = pd.Timedelta(minutes=settings.daemon_catchup_buffer_minutes)
    funding_slot = _PrefetchSlot("funding", settings.funding_prefetch_enabled, prefetch_fn)
    startup = _read_heartbeat(heartbeat_path)
    logger.info("[SYS] daemon start mode=%s pid=%d weights=%s state=%s heartbeat_stage=%s heartbeat_status=%s", settings.mode.value, os.getpid(), weights_path, state_path, (startup or {}).get("stage"), (startup or {}).get("status"))
    from src.strategy.store import strategy_values  # noqa: PLC0415

    store = strategy_values()
    logger.info("[SYS] strategy_store revision=%s example=%s", store.revision or "none", store.example)
    _handle_interrupted_stage(settings, heartbeat_path, now_fn())

    while max_iterations is None or iteration < max_iterations:
        if shutdown is not None and shutdown.requested:
            break
        iteration += 1
        try:
            state = _load_daemon_state(state_path)
        except DataIntegrityError as exc:
            logger.error("[SYS] daemon state corrupt path=%s error=%s", state_path, exc)
            _daemon_alert(settings, event="state_corrupt", detail=f"path={state_path.name} error={type(exc).__name__}", decision_time=None, now=now_fn(), dedupe_key=_state_corrupt_dedupe_key(state_path, now_fn()))
            try:
                write_heartbeat(heartbeat_path, decision_time=now_fn().normalize(), status="STATE_CORRUPT", attempts=0, consecutive_halts=consecutive_halts, now=now_fn(), detail=f"path={state_path.name} error={type(exc).__name__}")
            except Exception:
                logger.exception("[SYS] heartbeat write failed")
            _wait(DAEMON_POLL_INTERVAL_SECONDS)
            continue
        if state.pending_decision_time is not None:
            target = state.pending_decision_time
            attempts = state.attempts
        else:
            target = next_decision_time(state.last_processed_decision_time, now_fn())
            attempts = 0
        if state.pending_decision_time is not None or state.last_processed_decision_time is not None:
            earliest_fresh = (now_fn() - pd.Timedelta(hours=settings.max_signal_staleness_hours)).ceil("D")
            if target < earliest_fresh:
                skipped_last = earliest_fresh - pd.Timedelta(days=1)
                _daemon_alert(settings, event="day_skipped", detail=f"catchup skipped={target.date().isoformat()}..{skipped_last.date().isoformat()}", decision_time=skipped_last, now=now_fn(), dedupe_key=f"day_skipped:{target.date()}..{skipped_last.date()}")
                _save_daemon_state(state_path, state := DaemonState(last_processed_decision_time=skipped_last, pending_decision_time=None, attempts=0))
                target = earliest_fresh
                attempts = 0

        wait_until = target + DECISION_RELEASE_OFFSET + buffer_td
        remaining_seconds = (wait_until - now_fn()).total_seconds()
        prefetch_slots = (
            (funding_slot, target + pd.Timedelta(hours=settings.funding_prefetch_offset_hours)),
        )
        while remaining_seconds > 0:
            if shutdown is not None and shutdown.requested:
                break
            _run_due_prefetches(
                prefetch_slots, target, now_fn,
                functools.partial(_run_idle_until, _run_with_pulse, settings, now_fn, wait_until),
            )
            remaining_seconds = (wait_until - now_fn()).total_seconds()
            if remaining_seconds <= 0:
                break
            wait_seconds = _prefetch_wait_cap(
                prefetch_slots, target, now_fn(), min(remaining_seconds, DAEMON_POLL_INTERVAL_SECONDS),
            )
            _wait(wait_seconds, until=wait_until)
            if shutdown is not None and shutdown.requested:
                break
            remaining_seconds = (wait_until - now_fn()).total_seconds()
        if shutdown is not None and shutdown.requested:
            break

        venue_outcome: Any = None
        try:
            venue_outcome = _run_with_pulse("idle", _default_expected_by(settings, "idle", now_fn(), wait_until), functools.partial(venue_fn, target))
        except Exception:  # noqa: BLE001
            logger.exception("[SYS] venue capture failed decision_time=%s", target)
        if venue_outcome == "failed":
            _daemon_alert(settings, event="venue_capture_failed", detail=f"slot={_as_utc(target).strftime('%Y%m%d')}", decision_time=target, now=now_fn())
        if shutdown is not None and shutdown.requested:
            break
        refresh_expected = _default_expected_by(settings, "refresh", now_fn(), None)
        _beat("RUNNING", "refresh", expected_by=refresh_expected)
        stage_started = time.monotonic()

        report = None
        err = None
        try:
            report = _run_with_pulse("refresh", refresh_expected, functools.partial(refresh_step, target))  # RefreshReport | None; run_daemon staleness gate calls market_data_staleness_hours(FUTURES_DATA_DIR, now=now_fn())
        except Exception as exc:  # noqa: BLE001
            logger.exception("[SYS] data refresh failed")
            err = exc
        finally:
            refresh_s = time.monotonic() - stage_started
            _log_stage_elapsed("refresh", target, stage_started)
        refresh_note = _refresh_note(report, err)
        refresh_ok = err is None and (report is None or bool(getattr(report, "ok", True)))
        if not refresh_ok:
            try:
                from src.live.data_refresh import market_data_staleness_hours

                if report is not None and getattr(report, "staleness_hours", None) is not None:
                    staleness_h = float(getattr(report, "staleness_hours", float("inf")))
                else:
                    staleness_h = float(market_data_staleness_hours(FUTURES_DATA_DIR, now=now_fn()))
            except Exception:
                staleness_h = float("inf")
            refresh_summary = f"staleness_h={staleness_h:.1f} failed={report.failed}/{report.total} err={err}" if report is not None and hasattr(report, "failed") else f"staleness_h={staleness_h:.1f} failed=n/a err={err}"
            if report is not None and getattr(report, "funding_blocked", False):
                refresh_summary += " funding_blocked=True"
            if report is not None and hasattr(report, "incomplete"):
                incomplete_n = int(getattr(report, "incomplete", 0) or 0)
                req_inc = tuple(getattr(report, "required_incomplete", ()) or ())
                skipped_n = int(getattr(report, "deadline_skipped", 0) or 0)
                refresh_summary += f" incomplete={incomplete_n} required_incomplete={','.join(req_inc)} skipped={skipped_n}"
            if staleness_h <= settings.max_market_data_staleness_hours:
                _daemon_alert(settings, event="data_degraded", detail=refresh_summary, decision_time=target, now=now_fn(), dedupe_key=default_dedupe_key("data_degraded", target))
                logger.warning("[SYS] data refresh degraded; proceeding on cached panel staleness_h=%.1f", staleness_h)
            else:
                _daemon_alert(settings, event="data_refresh_failed", detail=refresh_summary, decision_time=target, now=now_fn(), dedupe_key=default_dedupe_key("data_refresh_failed", target))
                _beat("AWAITING_DATA", "idle", detail=refresh_summary, expected_by=_default_expected_by(settings, "idle", now_fn(), now_fn() + pd.Timedelta(seconds=DAEMON_POLL_INTERVAL_SECONDS)))
                try:
                    _wait(DAEMON_POLL_INTERVAL_SECONDS)
                except Exception:
                    logger.exception("[SYS] awaiting-data backoff wait failed decision_time=%s", target)
                continue
        if shutdown is not None and shutdown.requested:
            break
        if report is not None and tuple(getattr(report, "required_incomplete", ()) or ()):
            req_inc = tuple(getattr(report, "required_incomplete", ()) or ())
            _daemon_alert(settings, event="refresh_incomplete", detail=f"required_incomplete={','.join(req_inc)}", decision_time=target, now=now_fn())

        signal_status = "COMPLETE"
        failure_cause = ""
        strategy_report = None
        signal_expected = _default_expected_by(settings, "signal", now_fn(), None)
        _beat("RUNNING", "signal", expected_by=signal_expected)
        stage_started = time.monotonic()
        try:
            strategy_report = _run_with_pulse("signal", signal_expected, functools.partial(signal_step_fn, target))
        except (DataIntegrityError, CausalityViolation) as exc:
            logger.exception("[SYS] strategy step halted decision_time=%s", target)
            signal_status = "HALT"
            failure_cause = f"strategy_step {type(exc).__name__}: {exc}"
        except Exception as exc:  # noqa: BLE001
            logger.exception("[SYS] strategy step crashed decision_time=%s", target)
            signal_status = "HALT"
            failure_cause = f"strategy_step {type(exc).__name__}: {exc}"
        finally:
            signal_s = time.monotonic() - stage_started
            _log_stage_elapsed("signal", target, stage_started)

        if signal_status == "HALT":
            status = "HALT"
            consecutive_halts += 1
            if _halt_streak_alert_due(consecutive_halts, settings.alert_halt_streak):
                _daemon_alert(settings, event="halt_streak", detail=f"consecutive_halts={consecutive_halts} cause={failure_cause}", decision_time=target, now=now_fn(), dedupe_key=f"halt_streak:{target.isoformat()}:{consecutive_halts}")
            _beat_tick = now_fn()
            _beat_table = DAEMON_RETRY_BACKOFF_SECONDS[
                min(attempts, len(DAEMON_RETRY_BACKOFF_SECONDS) - 1)
            ]
            _beat_backoff = _ban_aware_backoff(_beat_table, _beat_tick.timestamp())
            _beat(status, "idle", detail=failure_cause, expected_by=_default_expected_by(settings, "idle", _beat_tick, _beat_tick + pd.Timedelta(seconds=_beat_backoff)))
            if _retry_or_skip(
                settings,
                state_path=state_path,
                last_processed=state.last_processed_decision_time,
                target=target,
                attempts=attempts,
                failure_cause=failure_cause,
                now_fn=now_fn,
                wait=_wait,
                shutdown=shutdown,
            ):
                break
            continue
        if shutdown is not None and shutdown.requested:
            break
        if strategy_report is not None:
            for alert in ml_tilt_boundary_alerts(
                strategy_report, decision_time=target, now=now_fn(),
                warn_days=settings.ml_tilt_retrain_warn_days,
                train_status=read_ml_tilt_train_status(Path(settings.ml_tilt_train_status_path)),
                deadline_offset=DECISION_RELEASE_OFFSET,
            ):
                _daemon_alert(settings, event=alert.event, detail=alert.detail, decision_time=target, now=now_fn(), dedupe_key=alert.dedupe_key)
        if strategy_report is not None and float(getattr(strategy_report, "venue_snapshot_age_days", 0.0) or 0.0) > settings.venue_rules_warn_age_days:
            _daemon_alert(settings, event="venue_rules_stale",
                          detail=f"age_days={float(getattr(strategy_report, 'venue_snapshot_age_days', 0.0)):.1f} snapshot={getattr(strategy_report, 'venue_snapshot', '')}",
                          decision_time=target, now=now_fn())

        try:
            prune_old_audit_logs(AUDIT_LOG_ROOT / "live", target)
        except Exception:
            logger.exception("[SYS] daemon audit prune failed decision_time=%s", target)

        report = None
        status = "HALT"
        execute_expected = _default_expected_by(settings, "execute", now_fn(), None)
        _beat("RUNNING", "execute", expected_by=execute_expected)
        stage_started = time.monotonic()
        durations_token = cycle_stage_durations.set((refresh_s, signal_s))
        try:
            report = _run_with_pulse("execute", execute_expected, functools.partial(_run_cycle_at, settings, target, weights_path, now_fn, shutdown))
            logger.info("[EVAL] daemon cycle decision_time=%s status=%s reason=%s", target, report.status, report.reason)
            status = report.status
            failure_cause = f"cycle status={status} reason={report.reason}"
        except Exception as exc:
            logger.exception("[SYS] daemon cycle crashed decision_time=%s", target)
            status = "HALT"
            failure_cause = f"cycle crashed {type(exc).__name__}"
        finally:
            cycle_stage_durations.reset(durations_token)
            _log_stage_elapsed("execute", target, stage_started)

        if status == "INTERRUPTED":
            _beat("INTERRUPTED", "execute", "shutdown_requested", expected_by=_default_expected_by(settings, "idle", now_fn(), now_fn() + pd.Timedelta(seconds=DAEMON_POLL_INTERVAL_SECONDS)))
            _save_daemon_state(state_path, DaemonState(last_processed_decision_time=state.last_processed_decision_time, pending_decision_time=target, attempts=attempts))
            break
        if status == "DEGRADED":
            degraded_detail = f"reasons={getattr(report, 'reason', None)} intents={getattr(report, 'intent_count', 0)}"
            freeze_only = set(filter(None, str(getattr(report, "reason", "") or "").split(","))) == {UNRESOLVED_ORDERS_REASON}
            if not freeze_only:
                _daemon_alert(settings, event="cycle_degraded", detail=degraded_detail, decision_time=target, now=now_fn(), dedupe_key=default_dedupe_key("cycle_degraded", target))
            try:
                tick = now_fn()
                write_heartbeat(heartbeat_path, decision_time=target, status="DEGRADED", attempts=attempts, consecutive_halts=consecutive_halts, now=tick, stage="idle", detail=degraded_detail, expected_by=_default_expected_by(settings, "idle", tick, tick + pd.Timedelta(seconds=DAEMON_POLL_INTERVAL_SECONDS)))
                _ping(status, tick)
            except Exception:
                logger.exception("[SYS] heartbeat write failed")
            try:
                _run_with_pulse("idle", _default_expected_by(settings, "idle", now_fn(), None), prune_fn)
            except Exception:  # noqa: BLE001
                logger.exception("[SYS] data prune failed decision_time=%s", target)
            _save_daemon_state(state_path, DaemonState(last_processed_decision_time=target, pending_decision_time=None, attempts=0))
            continue
        if status == "COMPLETE":
            consecutive_halts = 0
        else:
            consecutive_halts += 1
            if _halt_streak_alert_due(consecutive_halts, settings.alert_halt_streak):
                _daemon_alert(settings, event="halt_streak", detail=f"consecutive_halts={consecutive_halts} cause={failure_cause}", decision_time=target, now=now_fn(), dedupe_key=f"halt_streak:{target.isoformat()}:{consecutive_halts}")

        try:
            tick = now_fn()
            backoff = _ban_aware_backoff(
                DAEMON_RETRY_BACKOFF_SECONDS[min(attempts, len(DAEMON_RETRY_BACKOFF_SECONDS) - 1)],
                tick.timestamp(),
            ) if status != "COMPLETE" else DAEMON_POLL_INTERVAL_SECONDS
            write_heartbeat(heartbeat_path, decision_time=target, status=status, attempts=attempts, consecutive_halts=consecutive_halts, now=tick, stage="idle", detail=failure_cause, expected_by=_default_expected_by(settings, "idle", tick, tick + pd.Timedelta(seconds=backoff)))
            _ping(status, tick)
        except Exception:
            logger.exception("[SYS] heartbeat write failed")

        try:
            _run_with_pulse("idle", _default_expected_by(settings, "idle", now_fn(), None), prune_fn)
        except Exception:  # noqa: BLE001
            logger.exception("[SYS] data prune failed decision_time=%s", target)

        if status == "COMPLETE":
            if settings.alert_daily_digest:
                digest_extra = ""
                if strategy_report is not None:
                    digest_extra = f" decision_bar_missing={getattr(strategy_report, 'decision_bar_missing', 0)} venue_gap_excluded={','.join(getattr(strategy_report, 'venue_gap_excluded', ()) or ())}"
                digest_detail = f"intents={getattr(report, 'intent_count', 0)} reason={getattr(report, 'reason', None)} dropped_fraction={float(getattr(report, 'dropped_notional_fraction', 0.0)):.4f} {refresh_note}{_sizing_note(strategy_report)}{digest_extra}"
                _daemon_alert(settings, event="cycle_complete", detail=digest_detail, decision_time=target, now=now_fn(), dedupe_key=default_dedupe_key("cycle_complete", target))
            _save_daemon_state(state_path, DaemonState(last_processed_decision_time=target, pending_decision_time=None, attempts=0))
            continue
        if _retry_or_skip(
            settings,
            state_path=state_path,
            last_processed=state.last_processed_decision_time,
            target=target,
            attempts=attempts,
            failure_cause=failure_cause,
            now_fn=now_fn,
            wait=_wait,
            shutdown=shutdown,
        ):
            break
        continue
