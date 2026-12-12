"""Operator command for the daily ML tilt boundary job and its rehearsal mode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.application.ml_tilt_boundary_job import MlTiltRehearsal, run_ml_tilt_boundary_job
from src.common.errors import DataIntegrityError
from src.strategy.ml_tilt_status import MlTiltTrainStatus
from src.strategy.store import refuse_example_store

_EXIT_CODES: dict[str, int] = {
    "PLACED": 0,
    "UP_TO_DATE": 0,
    "AWAITING_DATA": 0,
    "REJECTED": 3,
    "FAILED": 1,
}
_DEFERRED_STATES: frozenset[str] = frozenset({"DEFERRED_MEMORY", "DEFERRED_DISK"})
_EXIT_REHEARSAL_REJECTED: int = 3
_EXIT_DEFERRED: int = 75
_EXIT_FAILED: int = 1


def _utc_day(raw: str) -> pd.Timestamp:
    parsed = pd.Timestamp(raw)
    return parsed.tz_localize("UTC") if parsed.tzinfo is None else parsed.tz_convert("UTC")


def _exit_code(status: MlTiltTrainStatus, now: pd.Timestamp) -> int:
    """Exit 75 for a deferral before its target boundary day; 1 once that day is reached or the target is unknown."""
    if status.state in _DEFERRED_STATES:
        before_target = status.boundary is not None and now.normalize() < status.boundary
        return _EXIT_DEFERRED if before_target else _EXIT_FAILED
    return _EXIT_CODES[status.state]


def run_ml_tilt_boundary_job_command(args: argparse.Namespace) -> None:
    """Run the boundary job (or one rehearsal) and exit with the code that matches the outcome.

    Raises:
        SystemExit: Exit 0 placed/up-to-date/awaiting, 75 deferred before the target boundary day,
            1 deferred on or after it, 3 rejected, 1 failed.
    """
    refuse_example_store("backtest ml-boundary-job")
    rehearse = _utc_day(args.rehearse) if args.rehearse else None
    now = pd.Timestamp.now(tz="UTC")
    try:
        result = run_ml_tilt_boundary_job(
            models_dir=Path(args.models_dir),
            status_path=Path(args.status_path),
            now=now,
            rehearse=rehearse,
        )
    except DataIntegrityError as exc:
        raise SystemExit(f"ml-boundary-job failed: {exc}") from exc
    except Exception as exc:
        raise SystemExit(f"ml-boundary-job failed: {exc!r}") from exc
    if isinstance(result, MlTiltRehearsal):
        print(result.to_json_line())  # noqa: T201 -- rehearsal prints its single JSON report line
        if result.gate != "PASS":
            raise SystemExit(_EXIT_REHEARSAL_REJECTED)
        return
    print(  # noqa: T201 -- one-line operator summary of the normal-mode outcome
        json.dumps(
            {
                "boundary": None if result.boundary is None else result.boundary.isoformat(),
                "state": result.state,
                "reason": result.reason,
                "sha256": result.sha256,
                "n_rows": result.n_rows,
            },
            sort_keys=True,
        )
    )
    code = _exit_code(result, now)
    if code:
        raise SystemExit(code)
