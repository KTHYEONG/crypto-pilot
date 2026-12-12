"""ML tilt train status file: durable round trip, absent and malformed reads."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.strategy.ml_tilt_status import MlTiltTrainStatus, read_ml_tilt_train_status, write_ml_tilt_train_status


def test_status_round_trip_and_absent_reads_none(tmp_path: Path) -> None:
    path = tmp_path / "state" / "status.json"
    assert read_ml_tilt_train_status(path) is None
    status = MlTiltTrainStatus(
        boundary=pd.Timestamp("2026-09-25", tz="UTC"),
        state="PLACED",
        reason="",
        sha256="ab" * 32,
        n_rows=42,
        at=pd.Timestamp("2026-12-12T21:20:00Z"),
    )

    write_ml_tilt_train_status(path, status)

    assert read_ml_tilt_train_status(path) == status


def test_malformed_status_reads_none_and_never_raises(tmp_path: Path) -> None:
    path = tmp_path / "status.json"
    path.write_text('{"state": "NOT_A_STATE"}', encoding="utf-8")
    assert read_ml_tilt_train_status(path) is None
    path.write_text("not json", encoding="utf-8")
    assert read_ml_tilt_train_status(path) is None
