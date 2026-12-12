"""ML tilt boundary job operator handler: outcome to exit-code mapping and one-line output."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pytest

import src.cli.commands.ml_tilt_job as job_cli
from src.application.ml_tilt_boundary_job import MlTiltRehearsal
from src.common.errors import DataIntegrityError
from src.strategy.ml_tilt_status import MlTiltTrainStatus

_AT = pd.Timestamp("2026-12-12T21:20:00Z")


def _status(state: str, boundary: pd.Timestamp | None = None) -> MlTiltTrainStatus:
    return MlTiltTrainStatus(boundary=boundary, state=state, reason="r", sha256="", n_rows=0, at=_AT)


def _args(tmp_path: Path, rehearse: str | None = None) -> argparse.Namespace:
    return argparse.Namespace(
        models_dir=str(tmp_path / "models"), status_path=str(tmp_path / "status.json"), rehearse=rehearse
    )


@pytest.mark.parametrize(
    ("state", "code"),
    [
        ("PLACED", None),
        ("UP_TO_DATE", None),
        ("AWAITING_DATA", None),
        ("REJECTED", 3),
        ("FAILED", 1),
    ],
)
def test_normal_outcome_maps_to_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], state: str, code: int | None
) -> None:
    monkeypatch.setattr(job_cli, "refuse_example_store", lambda _action: None)
    monkeypatch.setattr(job_cli, "run_ml_tilt_boundary_job", lambda **_kwargs: _status(state))

    if code is None:
        job_cli.run_ml_tilt_boundary_job_command(_args(tmp_path))
    else:
        with pytest.raises(SystemExit) as raised:
            job_cli.run_ml_tilt_boundary_job_command(_args(tmp_path))
        assert raised.value.code == code
    assert json.loads(capsys.readouterr().out)["state"] == state


def test_rehearsal_prints_one_line_and_rejects_on_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(job_cli, "refuse_example_store", lambda _action: None)
    report = MlTiltRehearsal(
        boundary=pd.Timestamp("2026-09-25", tz="UTC"),
        sha256="a",
        stored_sha256="b",
        n_rows=3,
        gate="REJECTED: n_rows",
        elapsed_s=1.0,
        max_rss_bytes=1,
    )
    monkeypatch.setattr(job_cli, "run_ml_tilt_boundary_job", lambda **_kwargs: report)

    with pytest.raises(SystemExit) as raised:
        job_cli.run_ml_tilt_boundary_job_command(_args(tmp_path, rehearse="2026-09-25"))

    assert raised.value.code == 3
    assert json.loads(capsys.readouterr().out)["gate"] == "REJECTED: n_rows"


def test_rehearsal_pass_returns_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(job_cli, "refuse_example_store", lambda _action: None)
    report = MlTiltRehearsal(
        boundary=pd.Timestamp("2026-09-25", tz="UTC"),
        sha256="a",
        stored_sha256="a",
        n_rows=3,
        gate="PASS",
        elapsed_s=1.0,
        max_rss_bytes=1,
    )
    monkeypatch.setattr(job_cli, "run_ml_tilt_boundary_job", lambda **_kwargs: report)

    job_cli.run_ml_tilt_boundary_job_command(_args(tmp_path, rehearse="2026-09-25"))

    assert json.loads(capsys.readouterr().out)["gate"] == "PASS"


@pytest.mark.parametrize("error", [DataIntegrityError("bad store"), RuntimeError("boom")])
def test_unexpected_errors_exit_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    monkeypatch.setattr(job_cli, "refuse_example_store", lambda _action: None)

    def fail(**_kwargs: object) -> None:
        raise error

    monkeypatch.setattr(job_cli, "run_ml_tilt_boundary_job", fail)

    with pytest.raises(SystemExit) as raised:
        job_cli.run_ml_tilt_boundary_job_command(_args(tmp_path))
    assert "ml-boundary-job failed" in str(raised.value.code)


_TARGET = pd.Timestamp("2026-12-13", tz="UTC")


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        (pd.Timestamp("2026-12-12T21:15:00Z"), 75),
        (pd.Timestamp("2026-12-12T23:59:00Z"), 75),
        (pd.Timestamp("2026-12-13T00:20:00Z"), 1),
        (pd.Timestamp("2026-12-13T21:15:00Z"), 1),
    ],
)
@pytest.mark.parametrize("state", ["DEFERRED_MEMORY", "DEFERRED_DISK"])
def test_deferral_exits_75_before_target_day_and_1_from_it(state: str, now: pd.Timestamp, expected: int) -> None:
    assert job_cli._exit_code(_status(state, _TARGET), now) == expected


def test_deferral_without_target_boundary_exits_1() -> None:
    assert job_cli._exit_code(_status("DEFERRED_MEMORY"), pd.Timestamp("2026-12-12T21:15:00Z")) == 1


def test_deferred_handler_exit_code_follows_target_day(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(job_cli, "refuse_example_store", lambda _action: None)
    today = pd.Timestamp.now(tz="UTC").normalize()

    monkeypatch.setattr(
        job_cli, "run_ml_tilt_boundary_job", lambda **_k: _status("DEFERRED_MEMORY", today + pd.Timedelta(days=1))
    )
    with pytest.raises(SystemExit) as before:
        job_cli.run_ml_tilt_boundary_job_command(_args(tmp_path))
    assert before.value.code == 75

    monkeypatch.setattr(job_cli, "run_ml_tilt_boundary_job", lambda **_k: _status("DEFERRED_MEMORY", today))
    with pytest.raises(SystemExit) as on_day:
        job_cli.run_ml_tilt_boundary_job_command(_args(tmp_path))
    assert on_day.value.code == 1
