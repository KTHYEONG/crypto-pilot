"""CI deploy gate: proceed only when the live daemon is idle."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from src.common.daemon_stages import BUSY_STAGES

EXIT_PROCEED: int = 0
EXIT_WAIT: int = 10

# Block just before signal release (23:00 UTC) to prevent submissions from being delayed by restart.
DECISION_WINDOW_LEAD_MINUTES: int = 15
# The daemon starts refresh within seconds of release, so a short grace after release still counts as release.
DECISION_PICKUP_GRACE_MINUTES: int = 10
# Strategy signal release hour (UTC); matches FLOW_MOM_TOP20.release_hour_utc.
DECISION_RELEASE_HOUR_UTC: int = 23
# Signal staleness upper bound in hours; matches LiveSettings.max_signal_staleness_hours.
DECISION_SIGNAL_STALENESS_HOURS: float = 26.0

# Covers worst-case retry path (02:00 UTC) plus 66m execution phase.
DEFAULT_MAX_WAIT_S: float = 3 * 3600.0
DEFAULT_STALE_AFTER_S: float = 2700.0


@dataclass(frozen=True, slots=True)
class GateDecision:
    action: Literal["proceed", "wait", "proceed_stale", "proceed_timeout"]
    reason: str


def _window_decision_day(now: datetime) -> datetime | None:
    now_utc = now.astimezone(UTC)
    base = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)
    hits: list[datetime] = []
    for delta in (-2, -1, 0, 1):
        day = base + timedelta(days=delta)
        start = day + timedelta(hours=DECISION_RELEASE_HOUR_UTC) - timedelta(minutes=DECISION_WINDOW_LEAD_MINUTES)
        end = day + timedelta(hours=DECISION_SIGNAL_STALENESS_HOURS)
        if start <= now_utc < end:
            hits.append(day)
    if not hits:
        return None
    return max(hits)


def _parse_heartbeat_time(raw: object) -> datetime | None:
    if not isinstance(raw, str):
        return None
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(UTC)


def _decide_in_window(
    heartbeat: Mapping[str, object] | None,
    *,
    now: datetime,
    window_day: datetime,
    waited_s: float,
    max_wait_s: float,
    stale_after_s: float,
) -> GateDecision:
    now_utc = now.astimezone(UTC)
    ts = _parse_heartbeat_time(heartbeat.get("ts") if heartbeat is not None else None)
    stage = heartbeat.get("stage") if heartbeat is not None else None
    if ts is not None:
        age_s = (now_utc - ts).total_seconds()
        stage_label = str(stage)
        if age_s > stale_after_s:
            return GateDecision("proceed_stale", f"stale:{stage_label} age_s={int(age_s)}")
        if waited_s >= max_wait_s:
            return GateDecision("proceed_timeout", f"max_wait:{stage_label} waited_s={int(waited_s)}")
    elif waited_s >= max_wait_s:
        return GateDecision("proceed_timeout", f"max_wait:unknown waited_s={int(waited_s)}")
    else:
        return GateDecision("wait", "decision_window:unknown_heartbeat")
    if stage in BUSY_STAGES:
        return GateDecision("wait", f"busy:{stage}")
    status = heartbeat.get("status") if heartbeat is not None else None
    decision_ts = _parse_heartbeat_time(heartbeat.get("decision_time") if heartbeat is not None else None)
    decision_day = decision_ts.replace(hour=0, minute=0, second=0, microsecond=0) if decision_ts is not None else None
    completed = status == "COMPLETE" and decision_day == window_day
    release_start = window_day + timedelta(hours=DECISION_RELEASE_HOUR_UTC) - timedelta(minutes=DECISION_WINDOW_LEAD_MINUTES)
    release_end = window_day + timedelta(hours=DECISION_RELEASE_HOUR_UTC, minutes=DECISION_PICKUP_GRACE_MINUTES)
    if release_start <= now_utc < release_end and not completed:
        return GateDecision("wait", "decision_window:release")
    if decision_day != window_day:
        return GateDecision("wait", "decision_window:awaiting_pickup")
    if completed:
        return GateDecision("proceed", "cycle_complete")
    status_label = str(status) if isinstance(status, str) else "unknown"
    return GateDecision("proceed", f"idle_in_window:{status_label}")


def decide_deploy(
    heartbeat: Mapping[str, object] | None,
    *,
    now: datetime,
    waited_s: float,
    max_wait_s: float,
    stale_after_s: float,
) -> GateDecision:
    """Decide whether CI may restart the live daemon now.

    Inside the decision window (from ``DECISION_WINDOW_LEAD_MINUTES`` before the day's
    ``DECISION_RELEASE_HOUR_UTC`` release until the signal staleness limit) the gate waits while
    a busy stage runs, while the release moment is unprotected (the window opens
    ``DECISION_WINDOW_LEAD_MINUTES`` before release through ``DECISION_PICKUP_GRACE_MINUTES``
    after it) and the window day is not COMPLETE, and while the daemon has not yet picked up the
    window day. Otherwise any idle state (COMPLETE, HALT back-off, AWAITING_DATA, DEGRADED)
    proceeds. Stale heartbeats and ``max_wait_s`` keep their existing escape semantics.

    Returns:
        ``GateDecision`` with action ``proceed`` | ``wait`` | ``proceed_stale`` | ``proceed_timeout``.
    Raises:
        ValueError: ``now`` is naive.
    """
    if now.tzinfo is None:
        raise ValueError("now must be tz-aware")
    window_day = _window_decision_day(now)
    if window_day is not None:
        return _decide_in_window(heartbeat, now=now, window_day=window_day, waited_s=waited_s, max_wait_s=max_wait_s, stale_after_s=stale_after_s)
    ts_raw = heartbeat.get("ts") if heartbeat is not None else None
    if not isinstance(ts_raw, str):
        return GateDecision("proceed", "no_heartbeat")
    try:
        ts = datetime.fromisoformat(ts_raw)
    except ValueError:
        return GateDecision("proceed", "no_heartbeat")
    if ts.tzinfo is None:
        return GateDecision("proceed", "no_heartbeat")
    stage = heartbeat.get("stage") if heartbeat is not None else None
    if stage not in BUSY_STAGES:
        return GateDecision("proceed", "idle")
    age_s = (now - ts).total_seconds()
    if age_s > stale_after_s:
        return GateDecision("proceed_stale", f"stale:{stage} age_s={int(age_s)}")
    if waited_s >= max_wait_s:
        return GateDecision("proceed_timeout", f"max_wait:{stage} waited_s={int(waited_s)}")
    return GateDecision("wait", f"busy:{stage}")


def main(argv: Sequence[str] | None = None) -> int:
    """Dependency-free deployment gate entry point waiting for daemon idle."""
    parser = argparse.ArgumentParser(description="Deploy gate: wait for daemon idle.")
    parser.add_argument("--heartbeat-file", required=True)
    parser.add_argument("--waited-s", type=float, required=True)
    parser.add_argument("--max-wait-s", type=float, default=DEFAULT_MAX_WAIT_S)
    parser.add_argument("--stale-after-s", type=float, default=DEFAULT_STALE_AFTER_S)
    parser.add_argument("--now", default=None)
    args = parser.parse_args(argv)
    raw = Path(args.heartbeat_file).read_text(encoding="utf-8")
    if not raw.strip():
        heartbeat: dict[str, object] | None = None
    else:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            heartbeat = None
        else:
            heartbeat = parsed if isinstance(parsed, dict) else None
    now = datetime.fromisoformat(args.now) if args.now is not None else datetime.now(UTC)
    decision = decide_deploy(
        heartbeat,
        now=now,
        waited_s=args.waited_s,
        max_wait_s=args.max_wait_s,
        stale_after_s=args.stale_after_s,
    )
    print(f"action={decision.action} reason={decision.reason}")  # noqa: T201 - contract-mandated CI output
    return EXIT_WAIT if decision.action == "wait" else EXIT_PROCEED


if __name__ == "__main__":
    raise SystemExit(main())
