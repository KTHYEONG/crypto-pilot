"""Staged alerts for the next ML tilt retrain boundary, derived from the strategy report and the VPS job status."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.strategy.ml_tilt_status import MlTiltTrainStatus

ML_TILT_JOB_STALE_AFTER: pd.Timedelta = pd.Timedelta(hours=26)
_FAILED_JOB_STATES: frozenset[str] = frozenset({"REJECTED", "FAILED", "DEFERRED_MEMORY", "DEFERRED_DISK"})


@dataclass(frozen=True, slots=True)
class BoundaryAlert:
    event: str
    detail: str
    dedupe_key: str


def ml_tilt_boundary_alerts(
    report: Any,
    *,
    decision_time: pd.Timestamp,
    now: pd.Timestamp,
    warn_days: int,
    train_status: MlTiltTrainStatus | None,
    deadline_offset: pd.Timedelta,
) -> tuple[BoundaryAlert, ...]:
    """Alerts due for the next retrain boundary; empty outside the warn window or on an incomplete report."""
    boundary = getattr(report, "ml_tilt_next_boundary", None)
    ready = getattr(report, "ml_tilt_next_boundary_ready", None)
    trainable_from = getattr(report, "ml_tilt_next_boundary_trainable_from", None)
    if not (isinstance(boundary, pd.Timestamp) and isinstance(ready, bool) and isinstance(trainable_from, pd.Timestamp)):
        return ()
    if boundary - decision_time > pd.Timedelta(days=warn_days):
        return ()
    base = (
        f"next_boundary={boundary.date().isoformat()} trainable_from={trainable_from.isoformat()} "
        f"deadline={(boundary + deadline_offset).isoformat()}"
    )
    boundary_key = boundary.isoformat()
    if ready:
        return (BoundaryAlert("ml_tilt_model_ready", base, f"ml_tilt_model_ready:{boundary_key}"),)
    if now < trainable_from:
        return (BoundaryAlert("ml_tilt_boundary_scheduled", base, f"ml_tilt_boundary_scheduled:{boundary_key}"),)
    due_key = f"ml_tilt_retrain_due:{decision_time.isoformat()}"
    if train_status is not None and train_status.boundary == boundary and train_status.state in _FAILED_JOB_STATES:
        detail = f"{base} job_state={train_status.state} job_reason={train_status.reason}"
        return (BoundaryAlert("ml_tilt_retrain_due", detail, due_key),)
    if train_status is None or train_status.at < now - ML_TILT_JOB_STALE_AFTER:
        return (BoundaryAlert("ml_tilt_retrain_due", f"{base} job_state=stale", due_key),)
    return (BoundaryAlert("ml_tilt_boundary_scheduled", base, f"ml_tilt_boundary_scheduled:{boundary_key}"),)
