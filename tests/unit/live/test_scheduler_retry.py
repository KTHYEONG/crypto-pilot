"""Retry-budget invariants for the live daemon scheduler."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import src.live.scheduler as scheduler
from src.common.daemon_stages import BUSY_STAGES
from src.live.lifecycle import ShutdownFlag
from src.live.runner import CycleReport
from src.live.settings import LiveSettings

TARGET = pd.Timestamp("2026-08-24 00:00Z")
READY = TARGET + scheduler.DECISION_RELEASE_OFFSET + pd.Timedelta(minutes=20)


def _run_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    iterations: int = 5,
    post_cycle: bool = False,
    shutdown_on_wait: bool = False,
    now: pd.Timestamp = READY,
    state_path: Path | None = None,
) -> tuple[list[float], list[tuple[str, str]], dict[str, Any], int]:
    monkeypatch.setattr(scheduler, "_strategy_params_present", lambda _: True, raising=False)
    monkeypatch.setattr(scheduler, "prune_old_audit_logs", lambda *_: 0)
    alerts: list[tuple[str, str]] = []
    monkeypatch.setattr(
        scheduler,
        "_daemon_alert",
        lambda _settings, *, event, detail, **_kwargs: alerts.append((event, detail)) or True,
    )
    calls: list[int] = []

    def fail_cycle(*_args: Any, **_kwargs: Any) -> CycleReport:
        calls.append(1)
        return CycleReport(status="HALT", reason="test failure", decision_time=TARGET, intent_count=0)

    if post_cycle:
        monkeypatch.setattr(scheduler, "run_shadow_cycle", fail_cycle)
    waits: list[float] = []
    shutdown = ShutdownFlag()

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        if shutdown_on_wait:
            shutdown.request("SIGTERM")

    def fail_signal(_target: pd.Timestamp) -> None:
        calls.append(1)
        raise RuntimeError("halt")

    settings = LiveSettings(alert_halt_streak=100)
    artifact = tmp_path / "weights.parquet"
    artifact.touch()
    state_path = state_path or tmp_path / "state.json"
    scheduler.run_daemon(
        settings,
        artifact,
        state_path,
        sleep_fn=sleep,
        now_fn=lambda: now,
        max_iterations=iterations,
        shutdown=shutdown if shutdown_on_wait else None,
        refresh_fn=lambda *_a, **_k: None,
        signal_step_fn=(lambda _target: None) if post_cycle else fail_signal,
        prune_fn=lambda: None,
        venue_fn=lambda _target: None,
    )
    return waits, alerts, json.loads(state_path.read_text(encoding="utf-8")), len(calls)


def test_signal_halt_persists_retry_beyond_five_attempts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, alerts, state, attempts = _run_failure(monkeypatch, tmp_path, iterations=6)

    assert attempts == 6
    assert all(event != "day_skipped" for event, _ in alerts)
    assert pd.Timestamp(state["pending_decision_time"]) == TARGET
    assert state["attempts"] == 6


def test_post_cycle_failure_retries_without_skipping(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, alerts, state, attempts = _run_failure(monkeypatch, tmp_path, post_cycle=True, iterations=6)

    assert attempts == 6
    assert all(event != "day_skipped" for event, _ in alerts)
    assert pd.Timestamp(state["pending_decision_time"]) == TARGET
    assert state["attempts"] == 6


def test_deadline_skips_pending_day_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    state_path = tmp_path / "state.json"
    previous = TARGET - pd.Timedelta(days=1)
    state_path.write_text(
        json.dumps({"last_processed_decision_time": previous.isoformat(), "pending_decision_time": TARGET.isoformat(), "attempts": 9}),
        encoding="utf-8",
    )
    next_release = READY + pd.Timedelta(days=1)
    _, alerts, state, _ = _run_failure(
        monkeypatch, tmp_path, iterations=1, now=next_release, state_path=state_path,
    )

    assert [event for event, _ in alerts].count("day_skipped") == 1
    assert pd.Timestamp(state["pending_decision_time"]) == TARGET + pd.Timedelta(days=1)
    assert pd.Timestamp(state["last_processed_decision_time"]) == TARGET


def test_fixed_deploy_recovers_within_deadline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(scheduler, "_strategy_params_present", lambda _: True, raising=False)
    monkeypatch.setattr(scheduler, "prune_old_audit_logs", lambda *_: 0)
    monkeypatch.setattr(scheduler, "_daemon_alert", lambda *_a, **_k: True)
    monkeypatch.setattr(
        scheduler,
        "run_shadow_cycle",
        lambda *_a, **_k: CycleReport(status="COMPLETE", reason=None, decision_time=TARGET, intent_count=0),
    )
    failures = {"left": 2}

    def flaky_signal(_target: pd.Timestamp) -> None:
        if failures["left"] > 0:
            failures["left"] -= 1
            raise RuntimeError("halt")

    artifact = tmp_path / "weights.parquet"
    artifact.touch()
    state_path = tmp_path / "state.json"
    scheduler.run_daemon(
        LiveSettings(),
        artifact,
        state_path,
        sleep_fn=lambda _seconds: None,
        now_fn=lambda: READY,
        max_iterations=3,
        refresh_fn=lambda *_a, **_k: None,
        signal_step_fn=flaky_signal,
        prune_fn=lambda: None,
        venue_fn=lambda _target: None,
    )
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert pd.Timestamp(state["last_processed_decision_time"]) == TARGET
    assert state["pending_decision_time"] is None


def test_halt_streak_alerts_fire_at_geometric_counts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(scheduler, "_strategy_params_present", lambda _: True, raising=False)
    monkeypatch.setattr(scheduler, "prune_old_audit_logs", lambda *_: 0)
    alerts: list[tuple[str, str]] = []
    monkeypatch.setattr(
        scheduler,
        "_daemon_alert",
        lambda _settings, *, event, detail, **_kwargs: alerts.append((event, detail)) or True,
    )
    artifact = tmp_path / "weights.parquet"
    artifact.touch()
    scheduler.run_daemon(
        LiveSettings(alert_halt_streak=2),
        artifact,
        tmp_path / "state.json",
        sleep_fn=lambda _seconds: None,
        now_fn=lambda: READY,
        max_iterations=9,
        refresh_fn=lambda *_a, **_k: None,
        signal_step_fn=lambda _target: (_ for _ in ()).throw(RuntimeError("halt")),
        prune_fn=lambda: None,
        venue_fn=lambda _target: None,
    )
    counts = [int(detail.split("consecutive_halts=")[1].split()[0]) for event, detail in alerts if event == "halt_streak"]
    assert counts == [2, 4, 8]


@pytest.mark.parametrize("post_cycle", [False, True])
def test_shutdown_during_backoff_keeps_attempt_pending(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, post_cycle: bool
) -> None:
    waits, alerts, state, attempts = _run_failure(
        monkeypatch, tmp_path, shutdown_on_wait=True, post_cycle=post_cycle
    )

    assert attempts == 1
    assert waits == [300.0]
    assert all(event != "day_skipped" for event, _ in alerts)
    assert pd.Timestamp(state["pending_decision_time"]) == TARGET
    assert state["attempts"] == 1


def test_shutdown_already_requested_aborts_before_first_wait(tmp_path: Path) -> None:
    shutdown = ShutdownFlag(requested=True)
    state_path = tmp_path / "state.json"
    assert scheduler._retry_or_skip(
        LiveSettings(),
        state_path=state_path,
        last_processed=None,
        target=TARGET,
        attempts=0,
        failure_cause="test failure",
        now_fn=lambda: READY,
        wait=lambda *_args: pytest.fail("shutdown must be checked before waiting"),
        shutdown=shutdown,
    )
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert state["attempts"] == 1
    assert pd.Timestamp(state["pending_decision_time"]) == TARGET


def test_busy_stage_members_are_the_only_interruptible_stages(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events: list[str] = []
    monkeypatch.setattr(
        scheduler,
        "_daemon_alert",
        lambda _settings, *, event, **_kwargs: events.append(event) or True,
    )
    heartbeat_path = tmp_path / "heartbeat.json"
    for stage in (*BUSY_STAGES, "idle"):
        heartbeat_path.write_text(
            json.dumps(
                {
                    "stage": stage,
                    "decision_time": TARGET.isoformat(),
                    "ts": READY.isoformat(),
                }
            ),
            encoding="utf-8",
        )
        scheduler._handle_interrupted_stage(LiveSettings(), heartbeat_path, READY)

    assert len(events) == len(BUSY_STAGES)
    assert set(events) == {"cycle_interrupted"}


def test_settings_reject_removed_attempt_cap_kwarg() -> None:
    with pytest.raises(ValueError, match="daemon_max_attempts_per_day"):
        LiveSettings(daemon_max_attempts_per_day=5)  # type: ignore[call-arg]


@pytest.mark.parametrize("post_cycle", [False, True])
def test_ban_wait_and_initial_heartbeat_share_release_deadline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, post_cycle: bool,
) -> None:
    monkeypatch.setattr(scheduler, "ip_ban_remaining_s", lambda now: 900.0)
    beats: list[dict[str, Any]] = []
    monkeypatch.setattr(scheduler, "write_heartbeat", lambda path, **fields: beats.append(fields))
    waits, _, state, calls = _run_failure(
        monkeypatch, tmp_path, post_cycle=post_cycle, shutdown_on_wait=True,
    )
    halt = next(beat for beat in beats if beat["status"] == "HALT")
    assert halt["expected_by"] >= READY + pd.Timedelta(seconds=905)
    assert waits == [300.0]
    assert calls == 1
    assert state["attempts"] == 1
