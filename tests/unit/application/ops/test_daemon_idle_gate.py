"""The CI deploy gate and the live daemon must agree on which stages are unsafe to interrupt."""

from __future__ import annotations

import subprocess
import sys
from datetime import timedelta

from src.application.ops import daemon_idle_gate
from src.common import daemon_stages
from src.live import daemon_idle


def test_gate_and_daemon_share_one_busy_stage_definition() -> None:
    assert daemon_idle_gate.BUSY_STAGES is daemon_stages.BUSY_STAGES
    assert daemon_idle.BUSY_STAGES is daemon_stages.BUSY_STAGES
    assert frozenset({"refresh", "signal", "execute"}) == daemon_stages.BUSY_STAGES


def test_gate_imports_without_the_project_environment() -> None:
    """The gate runs on a bare CI runner, so importing it must not pull third-party packages."""
    code = (
        "import sys; import src.application.ops.daemon_idle_gate; "
        "raise SystemExit(1 if {'pandas', 'numpy'} & set(sys.modules) else 0)"
    )
    completed = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)  # noqa: S603
    assert completed.returncode == 0, completed.stderr


def test_complete_cycle_in_window_proceeds() -> None:
    """A COMPLETE heartbeat for the window day releases the deploy gate."""
    from datetime import datetime, timedelta

    from src.application.ops.daemon_idle_gate import decide_deploy

    now = datetime(2026, 1, 2, 23, 0, tzinfo=daemon_idle_gate.UTC)
    heartbeat = {
        "ts": (now - timedelta(seconds=60)).isoformat(),
        "status": "COMPLETE",
        "decision_time": "2026-01-02T15:00:00+00:00",
        "stage": "idle",
    }
    decision = decide_deploy(heartbeat, now=now, waited_s=0.0, max_wait_s=600.0, stale_after_s=3600.0)
    assert (decision.action, decision.reason) == ("proceed", "cycle_complete")


def _gate(heartbeat: dict[str, object], now_iso: str, waited_s: float = 0.0) -> tuple[str, str]:
    from datetime import datetime

    from src.application.ops.daemon_idle_gate import decide_deploy

    now = datetime.fromisoformat(now_iso).replace(tzinfo=daemon_idle_gate.UTC)
    ts = (now - timedelta(seconds=60)).isoformat()
    decision = decide_deploy(
        {"ts": ts, **heartbeat}, now=now, waited_s=waited_s, max_wait_s=3 * 3600.0, stale_after_s=2700.0
    )
    return decision.action, decision.reason


def test_halt_idle_in_window_proceeds() -> None:
    action, reason = _gate(
        {"status": "HALT", "stage": "idle", "decision_time": "2026-01-02T00:00:00+00:00"},
        "2026-01-03T00:00:00",
    )
    assert (action, reason) == ("proceed", "idle_in_window:HALT")


def test_busy_in_window_waits() -> None:
    action, reason = _gate(
        {"status": "RUNNING", "stage": "execute", "decision_time": "2026-01-02T00:00:00+00:00"},
        "2026-01-02T23:00:00",
    )
    assert (action, reason) == ("wait", "busy:execute")


def test_release_lead_waits() -> None:
    action, reason = _gate(
        {"status": "HALT", "stage": "idle", "decision_time": "2026-01-01T00:00:00+00:00"},
        "2026-01-02T22:50:00",
    )
    assert (action, reason) == ("wait", "decision_window:release")


def test_awaiting_pickup_waits() -> None:
    action, reason = _gate(
        {"status": "HALT", "stage": "idle", "decision_time": "2026-01-01T00:00:00+00:00"},
        "2026-01-02T23:20:00",
    )
    assert (action, reason) == ("wait", "decision_window:awaiting_pickup")
