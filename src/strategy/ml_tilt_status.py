"""Daily ML tilt boundary training status file, written by the boundary job and read by the live daemon."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast, get_args

import pandas as pd

from src.common.durable_io import durable_write_text

_logger = logging.getLogger(__name__)

MlTiltTrainState = Literal[
    "PLACED", "UP_TO_DATE", "AWAITING_DATA", "DEFERRED_MEMORY", "DEFERRED_DISK", "REJECTED", "FAILED"
]
_STATES: frozenset[str] = frozenset(get_args(MlTiltTrainState))


@dataclass(frozen=True, slots=True)
class MlTiltTrainStatus:
    boundary: pd.Timestamp | None
    state: MlTiltTrainState
    reason: str
    sha256: str
    n_rows: int
    at: pd.Timestamp


def write_ml_tilt_train_status(path: Path, status: MlTiltTrainStatus) -> None:
    """Persist ``status`` as one JSON object, replacing any previous status atomically."""
    payload = {
        "boundary": None if status.boundary is None else status.boundary.isoformat(),
        "state": status.state,
        "reason": status.reason,
        "sha256": status.sha256,
        "n_rows": status.n_rows,
        "at": status.at.isoformat(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    durable_write_text(path, json.dumps(payload, sort_keys=True) + "\n")


def read_ml_tilt_train_status(path: Path) -> MlTiltTrainStatus | None:
    """Return the stored status, None when absent or malformed (malformed is logged, never raised)."""
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        state = str(raw["state"])
        if state not in _STATES:
            raise ValueError(f"unknown state {state!r}")
        boundary = raw["boundary"]
        return MlTiltTrainStatus(
            boundary=None if boundary is None else pd.Timestamp(boundary),
            state=cast(MlTiltTrainState, state),
            reason=str(raw["reason"]),
            sha256=str(raw["sha256"]),
            n_rows=int(raw["n_rows"]),
            at=pd.Timestamp(raw["at"]),
        )
    except (OSError, UnicodeDecodeError, ValueError, TypeError, KeyError) as exc:
        _logger.warning("[ALGO] ml tilt train status unreadable path=%s error=%s", path, exc)
        return None
