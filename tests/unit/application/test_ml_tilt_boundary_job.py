"""ML tilt boundary job: admission order, gated atomic placement, status, rehearsal and one-boundary runs."""

from __future__ import annotations

import dataclasses
import os
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.common.errors import DataIntegrityError
import src.application.ml_tilt_boundary_job as job
from src.application.ml_tilt_boundary_job import MlTiltJobSpec, MlTiltRehearsal, run_ml_tilt_boundary_job
from src.strategy.ml_tilt import (
    MlTiltModel,
    label_data_end,
    load_model_set,
    save_model,
    train_boundary_model,
)
from src.strategy.ml_tilt_status import MlTiltTrainStatus, read_ml_tilt_train_status
from src.strategy.store import EXAMPLE_STORE_ROOT, MlTiltValues, ml_tilt_values
from src.strategy.targets import FLOW_MOM_TOP20_ACCOUNT_UNIT

_SYMBOLS = ("AAAUSDT", "BBBUSDT", "CCCUSDT")
_REAL_FIT = job._fit
_SPEC = MlTiltJobSpec(min_available_bytes=1, source_start=pd.Timestamp("2021-01-01", tz="UTC"))
_HOUR_MS = 3_600_000


def _values() -> MlTiltValues:
    base = ml_tilt_values(EXAMPLE_STORE_ROOT)
    assert base is not None
    return dataclasses.replace(
        base,
        schedule_anchor=pd.Timestamp("2026-01-01", tz="UTC"),
        retrain_days=7,
        purge_days=2,
        feature_breadth=len(_SYMBOLS),
        min_train_rows=20,
        n_trees=5,
    )


def _stub_model(boundary: pd.Timestamp, values: MlTiltValues) -> MlTiltModel:
    """Synthetic model whose row count grows by retrain_days * breadth per boundary step."""
    grid = pd.date_range(values.schedule_anchor - pd.Timedelta(days=100), boundary + pd.Timedelta(days=30), freq="D")
    index = pd.MultiIndex.from_product([grid, list(_SYMBOLS)], names=["decision", "symbol"])
    rng = np.random.default_rng(7)
    features = pd.DataFrame(rng.normal(size=(len(index), 2)), index=index, columns=["f0", "f1"])
    labels = pd.Series(rng.normal(size=len(index)), index=index)
    return train_boundary_model(features, labels, boundary, values=values)


def _ohlcv_end(futures_root: Path, last_open: pd.Timestamp) -> None:
    path = futures_root / "ohlcv" / "1h" / "AAAUSDT.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = int(last_open.value // 1_000_000)
    pd.DataFrame({"timestamp": pd.array([stamp], dtype="int64"), "close": [1.0]}).to_parquet(path, index=False)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    values = _values()
    futures = tmp_path / "futures"
    models = tmp_path / "models"
    status = tmp_path / "status" / "status.json"
    monkeypatch.setattr(job, "ml_tilt_values", lambda: values)
    monkeypatch.setattr(job, "FUTURES_DATA_DIR", futures)
    fits: list[pd.Timestamp] = []

    def fake_fit(boundary: pd.Timestamp, values_: MlTiltValues, spec: MlTiltJobSpec) -> MlTiltModel:
        fits.append(boundary)
        return _stub_model(boundary, values_)

    monkeypatch.setattr(job, "_fit", fake_fit)
    target = values.schedule_anchor + pd.Timedelta(days=7)
    _ohlcv_end(
        futures,
        label_data_end(values, target, entry_hour_utc=FLOW_MOM_TOP20_ACCOUNT_UNIT.entry_hour_utc)
        + pd.Timedelta(hours=1),
    )
    return {"values": values, "models": models, "status": status, "fits": fits, "target": target}


def _seed(models: Path, values: MlTiltValues, boundary: pd.Timestamp) -> None:
    save_model(_stub_model(boundary, values), models)


def _listing(directory: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(directory.iterdir())} if directory.exists() else {}


def _run(env: dict[str, object], now: pd.Timestamp, **kwargs: object) -> MlTiltTrainStatus | MlTiltRehearsal:
    return run_ml_tilt_boundary_job(
        models_dir=env["models"],  # type: ignore[arg-type]
        status_path=env["status"],  # type: ignore[arg-type]
        now=now,
        mem_available=lambda: 10**12,
        spec=_SPEC,
        **kwargs,  # type: ignore[arg-type]
    )


def test_up_to_date_when_all_stored(env: dict[str, object]) -> None:
    values: MlTiltValues = env["values"]  # type: ignore[assignment]
    _seed(env["models"], values, values.schedule_anchor)  # type: ignore[arg-type]
    _seed(env["models"], values, env["target"])  # type: ignore[arg-type]
    now = values.schedule_anchor + pd.Timedelta(days=6, hours=12)

    status = _run(env, now)

    assert isinstance(status, MlTiltTrainStatus)
    assert status.state == "UP_TO_DATE"
    assert env["fits"] == []
    assert read_ml_tilt_train_status(env["status"]) == status  # type: ignore[arg-type]


def test_awaiting_data_reports_trainable_from(env: dict[str, object]) -> None:
    values: MlTiltValues = env["values"]  # type: ignore[assignment]
    _seed(env["models"], values, values.schedule_anchor)  # type: ignore[arg-type]
    before = _listing(env["models"])  # type: ignore[arg-type]
    short = label_data_end(values, env["target"], entry_hour_utc=FLOW_MOM_TOP20_ACCOUNT_UNIT.entry_hour_utc)  # type: ignore[arg-type]
    _ohlcv_end(job.FUTURES_DATA_DIR, short - pd.Timedelta(hours=3))
    now = values.schedule_anchor + pd.Timedelta(days=6, hours=12)

    status = _run(env, now)

    assert isinstance(status, MlTiltTrainStatus)
    assert status.state == "AWAITING_DATA"
    assert f"trainable_from={short.isoformat()}" in status.reason
    assert env["fits"] == []
    assert _listing(env["models"]) == before  # type: ignore[arg-type]


def test_deferred_memory_before_loading(env: dict[str, object], monkeypatch: pytest.MonkeyPatch) -> None:
    values: MlTiltValues = env["values"]  # type: ignore[assignment]
    _seed(env["models"], values, values.schedule_anchor)  # type: ignore[arg-type]

    def loader_must_not_run(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("training loader ran while memory was below the admission floor")

    monkeypatch.setattr(job, "_fit", loader_must_not_run)
    now = values.schedule_anchor + pd.Timedelta(days=6, hours=12)

    status = run_ml_tilt_boundary_job(
        models_dir=env["models"],  # type: ignore[arg-type]
        status_path=env["status"],  # type: ignore[arg-type]
        now=now,
        mem_available=lambda: 0,
        spec=_SPEC,
    )

    assert isinstance(status, MlTiltTrainStatus)
    assert status.state == "DEFERRED_MEMORY"
    assert status.boundary == env["target"]


def test_placed_atomically_and_status_written(env: dict[str, object]) -> None:
    values: MlTiltValues = env["values"]  # type: ignore[assignment]
    models: Path = env["models"]  # type: ignore[assignment]
    _seed(models, values, values.schedule_anchor)
    now = values.schedule_anchor + pd.Timedelta(days=6, hours=12)

    status = _run(env, now)

    assert isinstance(status, MlTiltTrainStatus)
    assert status.state == "PLACED"
    assert status.boundary == env["target"]
    placed = {m.boundary: m for m in load_model_set(models, values=values)}
    assert placed[env["target"]].sha256 == status.sha256  # type: ignore[index]
    assert placed[env["target"]].n_rows == status.n_rows  # type: ignore[index]
    assert not (models / ".staging").exists()
    assert read_ml_tilt_train_status(env["status"]) == status  # type: ignore[arg-type]


def test_rejected_gate_leaves_models_untouched(env: dict[str, object], monkeypatch: pytest.MonkeyPatch) -> None:
    values: MlTiltValues = env["values"]  # type: ignore[assignment]
    models: Path = env["models"]  # type: ignore[assignment]
    _seed(models, values, values.schedule_anchor)
    before = _listing(models)

    def bad_fit(boundary: pd.Timestamp, values_: MlTiltValues, spec: MlTiltJobSpec) -> MlTiltModel:
        return dataclasses.replace(_stub_model(boundary, values_), n_rows=1)

    monkeypatch.setattr(job, "_fit", bad_fit)
    now = values.schedule_anchor + pd.Timedelta(days=6, hours=12)

    status = _run(env, now)

    assert isinstance(status, MlTiltTrainStatus)
    assert status.state == "REJECTED"
    assert "n_rows" in status.reason
    assert _listing(models) == before
    assert not (models / ".staging").exists()
    assert read_ml_tilt_train_status(env["status"]) == status  # type: ignore[arg-type]


def test_rehearse_never_writes_models_or_status(env: dict[str, object]) -> None:
    values: MlTiltValues = env["values"]  # type: ignore[assignment]
    models: Path = env["models"]  # type: ignore[assignment]
    _seed(models, values, values.schedule_anchor)
    _seed(models, values, env["target"])  # type: ignore[arg-type]
    before = _listing(models)
    stored_target = {m.boundary: m for m in load_model_set(models, values=values)}[env["target"]]  # type: ignore[index]

    report = _run(env, values.schedule_anchor, rehearse=env["target"])

    assert isinstance(report, MlTiltRehearsal)
    assert report.gate == "PASS"
    assert report.stored_sha256 == stored_target.sha256
    assert report.max_rss_bytes > 0
    assert _listing(models) == before
    assert not env["status"].exists()  # type: ignore[attr-defined]
    assert not (models / ".staging").exists()
    assert sorted(os.listdir(models)) == sorted(before)


def test_one_boundary_per_run(env: dict[str, object]) -> None:
    values: MlTiltValues = env["values"]  # type: ignore[assignment]
    models: Path = env["models"]  # type: ignore[assignment]
    _seed(models, values, values.schedule_anchor)
    now = values.schedule_anchor + pd.Timedelta(days=13, hours=12)

    status = _run(env, now)

    assert isinstance(status, MlTiltTrainStatus)
    assert status.state == "PLACED"
    assert env["fits"] == [env["target"]]
    assert {m.boundary for m in load_model_set(models, values=values)} == {
        values.schedule_anchor,
        env["target"],
    }


def test_rehearse_line_is_one_json_object(env: dict[str, object]) -> None:
    import json

    values: MlTiltValues = env["values"]  # type: ignore[assignment]
    _seed(env["models"], values, values.schedule_anchor)  # type: ignore[arg-type]
    report = _run(env, values.schedule_anchor, rehearse=values.schedule_anchor)

    assert isinstance(report, MlTiltRehearsal)
    parsed = json.loads(report.to_json_line())
    assert set(parsed) == {"boundary", "sha256", "stored_sha256", "n_rows", "gate", "elapsed_s", "max_rss_bytes"}
    assert parsed["gate"] == "PASS"


def test_missing_ml_tilt_section_is_rejected_with_status(
    env: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(job, "ml_tilt_values", lambda: None)

    status = _run(env, pd.Timestamp("2026-01-05", tz="UTC"))

    assert isinstance(status, MlTiltTrainStatus)
    assert status.state == "REJECTED"
    assert "[ml_tilt]" in status.reason
    assert read_ml_tilt_train_status(env["status"]) == status  # type: ignore[arg-type]


def test_unexpected_failure_writes_failed_status_and_reraises(
    env: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    values: MlTiltValues = env["values"]  # type: ignore[assignment]
    _seed(env["models"], values, values.schedule_anchor)  # type: ignore[arg-type]

    def boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("loader exploded")

    monkeypatch.setattr(job, "_fit", boom)
    now = values.schedule_anchor + pd.Timedelta(days=6, hours=12)

    with pytest.raises(RuntimeError, match="loader exploded"):
        _run(env, now)
    status = read_ml_tilt_train_status(env["status"])  # type: ignore[arg-type]
    assert status is not None
    assert status.state == "FAILED"
    assert status.boundary == env["target"]


def test_fit_requests_training_window_and_audit(env: dict[str, object], monkeypatch: pytest.MonkeyPatch) -> None:
    values: MlTiltValues = env["values"]  # type: ignore[assignment]
    target: pd.Timestamp = env["target"]  # type: ignore[assignment]
    seen: dict[str, object] = {}

    def fake_load(request: object, *, settlement_audit: str) -> object:
        seen["request"] = request
        seen["audit"] = settlement_audit
        return types.SimpleNamespace(
            hourly_panels={"close": pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"))},
            funding_by_symbol={},
            root=str(env["models"]),
        )

    monkeypatch.setattr(job, "load_strategy_source", fake_load)
    monkeypatch.setattr(job, "build_ml_tilt_features", lambda *_a, **_k: pd.DataFrame())
    monkeypatch.setattr(job, "train_gated_boundary_model", lambda *_a, **kw: _stub_model(kw["boundary"], values))

    model = _REAL_FIT(target, values, _SPEC)

    request = seen["request"]
    assert seen["audit"] == "training_1h"
    assert request.evaluation_end == target + pd.Timedelta(days=1)  # type: ignore[attr-defined]
    assert request.source_start == _SPEC.source_start  # type: ignore[attr-defined]
    assert model.boundary == target


def test_missing_data_root_awaits_data(env: dict[str, object]) -> None:
    values: MlTiltValues = env["values"]  # type: ignore[assignment]
    _seed(env["models"], values, values.schedule_anchor)  # type: ignore[arg-type]
    for path in (job.FUTURES_DATA_DIR / "ohlcv" / "1h").glob("*.parquet"):
        path.unlink()
    (job.FUTURES_DATA_DIR / "ohlcv" / "1h").rmdir()

    status = _run(env, values.schedule_anchor + pd.Timedelta(days=6, hours=12))

    assert isinstance(status, MlTiltTrainStatus)
    assert status.state == "AWAITING_DATA"


def test_rehearse_unstored_boundary_is_rejected(env: dict[str, object]) -> None:
    values: MlTiltValues = env["values"]  # type: ignore[assignment]
    _seed(env["models"], values, values.schedule_anchor)  # type: ignore[arg-type]

    with pytest.raises(DataIntegrityError, match="not a stored model"):
        _run(env, values.schedule_anchor, rehearse=env["target"])  # type: ignore[arg-type]


def test_rehearse_gate_rejection_is_reported(env: dict[str, object], monkeypatch: pytest.MonkeyPatch) -> None:
    values: MlTiltValues = env["values"]  # type: ignore[assignment]
    target: pd.Timestamp = env["target"]  # type: ignore[assignment]
    _seed(env["models"], values, values.schedule_anchor)  # type: ignore[arg-type]
    _seed(env["models"], values, target)  # type: ignore[arg-type]

    def wrong_rows(boundary: pd.Timestamp, values_: MlTiltValues, spec: MlTiltJobSpec) -> MlTiltModel:
        return dataclasses.replace(_stub_model(boundary, values_), n_rows=1)

    monkeypatch.setattr(job, "_fit", wrong_rows)
    report = _run(env, values.schedule_anchor, rehearse=target)

    assert isinstance(report, MlTiltRehearsal)
    assert report.gate.startswith("REJECTED: n_rows")


def test_rehearse_training_error_is_reported_as_gate(env: dict[str, object], monkeypatch: pytest.MonkeyPatch) -> None:
    values: MlTiltValues = env["values"]  # type: ignore[assignment]
    target: pd.Timestamp = env["target"]  # type: ignore[assignment]
    _seed(env["models"], values, values.schedule_anchor)  # type: ignore[arg-type]
    _seed(env["models"], values, target)  # type: ignore[arg-type]

    def unrecorded(*_args: object, **_kwargs: object) -> None:
        raise DataIntegrityError("unrecorded early end affects training rows")

    monkeypatch.setattr(job, "_fit", unrecorded)
    report = _run(env, values.schedule_anchor, rehearse=target)

    assert isinstance(report, MlTiltRehearsal)
    assert report.gate.startswith("REJECTED: unrecorded")
    assert report.sha256 == ""


def test_post_placement_reload_failure_removes_placed_file(
    env: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    values: MlTiltValues = env["values"]  # type: ignore[assignment]
    models: Path = env["models"]  # type: ignore[assignment]
    _seed(models, values, values.schedule_anchor)
    before = _listing(models)
    real_load = job.load_model_set
    calls = {"n": 0}

    def load_then_fail(directory: Path, *, values: MlTiltValues) -> object:
        calls["n"] += 1
        if calls["n"] == 2:
            raise DataIntegrityError("ml tilt model digest mismatch: placed.json")
        return real_load(directory, values=values)

    monkeypatch.setattr(job, "load_model_set", load_then_fail)
    status = _run(env, values.schedule_anchor + pd.Timedelta(days=6, hours=12))

    assert isinstance(status, MlTiltTrainStatus)
    assert status.state == "REJECTED"
    assert _listing(models) == before


def test_place_refuses_to_overwrite_existing_model(env: dict[str, object]) -> None:
    values: MlTiltValues = env["values"]  # type: ignore[assignment]
    models: Path = env["models"]  # type: ignore[assignment]
    _seed(models, values, values.schedule_anchor)
    existing = _stub_model(values.schedule_anchor, values)

    with pytest.raises(DataIntegrityError, match="already present"):
        job._place(existing, models, values)
    assert not (models / ".staging").exists()


def test_mem_available_reads_meminfo_and_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    assert job._mem_available_bytes() > 0

    class Unreadable:
        def __init__(self, *_args: object) -> None:
            pass

        def read_text(self, **_kwargs: object) -> str:
            raise OSError("no procfs")

    monkeypatch.setattr(job, "Path", Unreadable)
    assert job._mem_available_bytes() == 0


def test_empty_ohlcv_root_has_no_data_end(env: dict[str, object], tmp_path: Path) -> None:
    empty = tmp_path / "empty_1h"
    empty.mkdir()
    assert job._ohlcv_data_end(empty) is None


def test_mem_available_zero_when_field_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    class MeminfoWithoutAvailable:
        def __init__(self, *_args: object) -> None:
            pass

        def read_text(self, **_kwargs: object) -> str:
            return "MemTotal:       16000000 kB\n"

    monkeypatch.setattr(job, "Path", MeminfoWithoutAvailable)
    assert job._mem_available_bytes() == 0
