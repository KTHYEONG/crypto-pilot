from __future__ import annotations

import dataclasses
import types

import pandas as pd
import pytest

from src.live.alerting import EVENT_INFO, event_severity
from src.live.ml_tilt_alerts import ML_TILT_JOB_STALE_AFTER, ml_tilt_boundary_alerts
from src.live.scheduler import DECISION_RELEASE_OFFSET
from src.strategy.ml_tilt_status import MlTiltTrainStatus

B = pd.Timestamp("2026-12-25 00:00Z")
T = B - pd.Timedelta(days=1)
DECISION = B - pd.Timedelta(days=3)


def _report(boundary=B, ready=False, trainable_from=T):
    return types.SimpleNamespace(
        ml_tilt_next_boundary=boundary, ml_tilt_next_boundary_ready=ready,
        ml_tilt_next_boundary_trainable_from=trainable_from,
    )


def _status(state, boundary=B, at=None, reason="boom"):
    return MlTiltTrainStatus(
        boundary=boundary, state=state, reason=reason, sha256="", n_rows=0,
        at=DECISION if at is None else at,
    )


def _alerts(report=None, *, decision=DECISION, now=None, status=None, warn_days=14):
    return ml_tilt_boundary_alerts(
        _report() if report is None else report, decision_time=decision,
        now=decision if now is None else now, warn_days=warn_days, train_status=status,
        deadline_offset=DECISION_RELEASE_OFFSET,
    )


def test_outside_window_is_silent() -> None:
    far = _report(boundary=DECISION + pd.Timedelta(days=20), trainable_from=DECISION + pd.Timedelta(days=19))
    assert _alerts(far, warn_days=14) == ()


def test_scheduled_key_is_one_per_boundary() -> None:
    first = _alerts(decision=B - pd.Timedelta(days=5))
    second = _alerts(decision=B - pd.Timedelta(days=4))
    assert [a.event for a in first] == ["ml_tilt_boundary_scheduled"]
    assert first[0].dedupe_key == second[0].dedupe_key == f"ml_tilt_boundary_scheduled:{B.isoformat()}"


@pytest.mark.parametrize("state", ["REJECTED", "FAILED", "DEFERRED_MEMORY", "DEFERRED_DISK"])
def test_failed_job_is_due_with_job_state(state: str) -> None:
    now = T + pd.Timedelta(hours=1)
    (alert,) = _alerts(now=now, decision=T + pd.Timedelta(hours=2), status=_status(state, at=now - pd.Timedelta(hours=1)))
    assert alert.event == "ml_tilt_retrain_due"
    assert f"job_state={state} job_reason=boom" in alert.detail
    assert alert.dedupe_key == f"ml_tilt_retrain_due:{(T + pd.Timedelta(hours=2)).isoformat()}"


def test_fresh_awaiting_is_not_due() -> None:
    now = T + pd.Timedelta(hours=1)
    (alert,) = _alerts(now=now, status=_status("AWAITING_DATA", at=now - pd.Timedelta(hours=1)))
    assert alert.event == "ml_tilt_boundary_scheduled"


def test_failed_status_for_other_boundary_is_not_due() -> None:
    now = T + pd.Timedelta(hours=1)
    other = _status("REJECTED", boundary=B + pd.Timedelta(days=30), at=now - pd.Timedelta(hours=1))
    (alert,) = _alerts(now=now, status=other)
    assert alert.event == "ml_tilt_boundary_scheduled"


def test_stale_or_missing_status_is_due_after_trainable() -> None:
    now = T + pd.Timedelta(hours=1)
    (missing,) = _alerts(now=now, status=None)
    assert missing.event == "ml_tilt_retrain_due"
    assert missing.detail.endswith("job_state=stale")
    stale = _status("AWAITING_DATA", at=now - ML_TILT_JOB_STALE_AFTER - pd.Timedelta(minutes=1))
    assert _alerts(now=now, status=stale)[0].event == "ml_tilt_retrain_due"


def test_job_staleness_boundary_is_26_hours() -> None:
    now = T + pd.Timedelta(hours=1)
    fresh = _status("AWAITING_DATA", at=now - pd.Timedelta(hours=25, minutes=59))
    stale = _status("AWAITING_DATA", at=now - pd.Timedelta(hours=26, minutes=1))
    assert _alerts(now=now, status=fresh)[0].event == "ml_tilt_boundary_scheduled"
    assert _alerts(now=now, status=stale)[0].event == "ml_tilt_retrain_due"


def test_ready_notice_is_one_per_boundary() -> None:
    first = _alerts(_report(ready=True), decision=B - pd.Timedelta(days=5))
    second = _alerts(_report(ready=True), decision=B - pd.Timedelta(days=1))
    assert [a.event for a in first] == ["ml_tilt_model_ready"]
    assert first[0].dedupe_key == second[0].dedupe_key == f"ml_tilt_model_ready:{B.isoformat()}"
    assert first[0].detail == second[0].detail
    assert f"trainable_from={T.isoformat()}" in first[0].detail
    assert f"deadline={(B + DECISION_RELEASE_OFFSET).isoformat()}" in first[0].detail


def test_missing_fields_are_silent() -> None:
    assert _alerts(types.SimpleNamespace()) == ()
    assert _alerts(_report(trainable_from=None)) == ()
    assert _alerts(_report(ready=None)) == ()


def test_trainable_from_is_label_data_end_for_store_values(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.live.strategy_book as strategy_book
    from src.strategy.ml_tilt import label_data_end
    from src.strategy.store import EXAMPLE_STORE_ROOT, ml_tilt_values
    from src.strategy.targets import FLOW_MOM_TOP20

    base = ml_tilt_values(EXAMPLE_STORE_ROOT)
    assert base is not None
    production = dataclasses.replace(base, purge_days=5, horizon_days=3)
    monkeypatch.setattr(strategy_book, "ml_tilt_values", lambda *a, **k: production)
    assert FLOW_MOM_TOP20.entry_hour_utc == 0
    assert strategy_book.ml_tilt_trainable_from(B) == pd.Timestamp("2026-12-24 00:00Z")
    assert strategy_book.ml_tilt_trainable_from(B) == label_data_end(
        production, B, entry_hour_utc=FLOW_MOM_TOP20.entry_hour_utc,
    )


def test_daemon_wires_staged_alerts(tmp_path, monkeypatch) -> None:
    import src.live.scheduler as sched
    from src.live.runner import CycleReport
    from src.live.settings import LiveSettings

    monkeypatch.setattr(sched, "_strategy_params_present", lambda settings: True, raising=False)
    monkeypatch.setattr(sched, "_resolve_heartbeat_path", lambda s: tmp_path / "hb.json")
    monkeypatch.setattr(sched, "prune_old_audit_logs", lambda *a, **k: 0)
    alerts: list[str] = []
    monkeypatch.setattr(sched, "_daemon_alert", lambda s, *, event, detail, decision_time, now, **_k: alerts.append(event))
    target = pd.Timestamp("2026-12-11 00:00Z")
    monkeypatch.setattr(sched, "run_shadow_cycle", lambda *a, **k: CycleReport(status="COMPLETE", reason=None, decision_time=target, intent_count=0))
    report = types.SimpleNamespace(
        venue_snapshot_age_days=0.0, venue_snapshot="v.json", decision_bar_missing=0, venue_gap_excluded=(),
        exposure=0.0, equity_usdt=1.0, unit_observations=1,
        ml_tilt_next_boundary=target + pd.Timedelta(days=10), ml_tilt_next_boundary_ready=False,
        ml_tilt_next_boundary_trainable_from=target + pd.Timedelta(days=9),
    )
    artifact = tmp_path / "w.parquet"
    artifact.touch()
    sched.run_daemon(
        LiveSettings(
            heartbeat_path=str(tmp_path / "hb.json"), ml_tilt_retrain_warn_days=14,
            ml_tilt_train_status_path=str(tmp_path / "missing_status.json"),
        ),
        artifact, tmp_path / "state.json",
        sleep_fn=lambda s: None, now_fn=lambda: target + sched.DECISION_RELEASE_OFFSET + pd.Timedelta(minutes=20),
        max_iterations=1, refresh_fn=lambda t: None,
        signal_step_fn=lambda t: report, prune_fn=lambda: None, venue_fn=lambda t: "captured",
        prefetch_fn=lambda t: None,
    )
    assert "ml_tilt_boundary_scheduled" in alerts
    assert "ml_tilt_retrain_due" not in alerts


def test_event_info_registers_new_events() -> None:
    assert event_severity("ml_tilt_boundary_scheduled") == "NOTICE"
    assert event_severity("ml_tilt_model_ready") == "NOTICE"
    assert event_severity("ml_tilt_retrain_due") == "WARNING"
    assert "00:20 UTC" in EVENT_INFO["ml_tilt_boundary_scheduled"]["impact"]
