"""Daily ML tilt boundary job: train at most one missing boundary model, gate it, and place it atomically."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import resource
import shutil
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pandas as pd

from src.application.strategy_account import strategy_execution_specs
from src.common.errors import DataIntegrityError
from src.common.paths import FUTURES_DATA_DIR
from src.core.instrument_settlements import settlement_registry_for_root
from src.engine.backtest_evidence import StrategyReportPeriod
from src.engine.strategy_backtest import StrategyBacktestRequest, build_ml_tilt_features, load_strategy_source
from src.strategy.ml_tilt import (
    MlTiltModel,
    boundary_schedule,
    label_data_end,
    load_model_set,
    save_model,
)
from src.strategy.ml_tilt_gates import assert_boundary_extension
from src.strategy.ml_tilt_status import MlTiltTrainState, MlTiltTrainStatus, write_ml_tilt_train_status
from src.strategy.ml_tilt_training import train_gated_boundary_model
from src.strategy.store import MlTiltValues, ml_tilt_values
from src.strategy.targets import FLOW_MOM_TOP20_ACCOUNT_UNIT

_logger = logging.getLogger(__name__)

_STAGING_DIRNAME: Final = ".staging"
_TRAIN_INITIAL_EQUITY: Final = 100000.0
# Boundaries up to the next UTC day are due, so a run on boundary day B (00:20 UTC slot) targets B.
_SCHEDULE_LOOKAHEAD: Final = pd.Timedelta(days=1)
# One-day evaluation window around the boundary; training rows are bounded by purge_days, not by this window.
_SOURCE_WINDOW_PAD: Final = pd.Timedelta(days=1)
_HOUR: Final = pd.Timedelta(hours=1)
_KIB: Final = 1024


@dataclass(frozen=True, slots=True)
class MlTiltJobSpec:
    min_available_bytes: int
    source_start: pd.Timestamp


ML_TILT_JOB: Final = MlTiltJobSpec(
    min_available_bytes=int(3.5 * 2**30),
    source_start=pd.Timestamp("2021-01-01", tz="UTC"),
)


@dataclass(frozen=True, slots=True)
class MlTiltRehearsal:
    boundary: pd.Timestamp
    sha256: str
    stored_sha256: str
    n_rows: int
    gate: str
    elapsed_s: float
    max_rss_bytes: int

    def to_json_line(self) -> str:
        return json.dumps(
            {
                "boundary": self.boundary.isoformat(),
                "sha256": self.sha256,
                "stored_sha256": self.stored_sha256,
                "n_rows": self.n_rows,
                "gate": self.gate,
                "elapsed_s": round(self.elapsed_s, 3),
                "max_rss_bytes": self.max_rss_bytes,
            },
            sort_keys=True,
        )


@dataclass(slots=True)
class _Run:
    boundary: pd.Timestamp | None = None


def run_ml_tilt_boundary_job(
    *,
    models_dir: Path,
    status_path: Path,
    now: pd.Timestamp,
    rehearse: pd.Timestamp | None = None,
    spec: MlTiltJobSpec = ML_TILT_JOB,
    mem_available: Callable[[], int] = lambda: _mem_available_bytes(),
) -> MlTiltTrainStatus | MlTiltRehearsal:
    """Place the earliest missing boundary model, or rehearse one stored boundary without writing state.

    Normal mode writes ``status_path`` for every outcome and returns its status. Rehearse mode
    (``rehearse`` set to a stored boundary) trains that boundary into a temporary directory, gates it
    against its stored predecessor, and returns a report; it never writes the status file or any model.

    Raises:
        DataIntegrityError: Rehearse target is not a stored model, or a stored model is invalid.
        Exception: Unexpected failures in normal mode are recorded as ``FAILED`` and re-raised.
    """
    if rehearse is not None:
        return _rehearse(models_dir, _required_values(), rehearse, spec)
    run = _Run()
    try:
        status = _normal(models_dir, _required_values(), now, spec, mem_available, run)
    except DataIntegrityError as exc:
        status = _status(run.boundary, "REJECTED", str(exc), "", 0, now)
    except Exception as exc:
        write_ml_tilt_train_status(status_path, _status(run.boundary, "FAILED", repr(exc), "", 0, now))
        raise
    write_ml_tilt_train_status(status_path, status)
    _logger.info(
        "[ALGO] stage=ml_tilt_boundary state=%s boundary=%s reason=%s",
        status.state,
        status.boundary.isoformat() if status.boundary is not None else "-",
        status.reason,
    )
    return status


def _required_values() -> MlTiltValues:
    values = ml_tilt_values()
    if values is None:
        raise DataIntegrityError("ml tilt boundary job requires the [ml_tilt] section in the strategy store")
    return values


def _normal(
    models_dir: Path,
    values: MlTiltValues,
    now: pd.Timestamp,
    spec: MlTiltJobSpec,
    mem_available: Callable[[], int],
    run: _Run,
) -> MlTiltTrainStatus:
    stored = load_model_set(models_dir, values=values)
    stored_boundaries = {m.boundary for m in stored}
    until = now.normalize() + _SCHEDULE_LOOKAHEAD
    missing = [b for b in boundary_schedule(values, until) if b not in stored_boundaries]
    if not missing:
        return _status(None, "UP_TO_DATE", f"all scheduled boundaries up to {until.isoformat()} stored", "", 0, now)

    target = missing[0]
    run.boundary = target
    strategy = FLOW_MOM_TOP20_ACCOUNT_UNIT
    needed = label_data_end(values, target, entry_hour_utc=strategy.entry_hour_utc)
    data_end = _ohlcv_data_end(FUTURES_DATA_DIR / "ohlcv" / "1h")
    if data_end is None or data_end < needed:
        return _status(target, "AWAITING_DATA", f"trainable_from={needed.isoformat()}", "", 0, now)

    available = mem_available()
    if available < spec.min_available_bytes:
        return _status(
            target, "DEFERRED_MEMORY", f"mem_available={available} below {spec.min_available_bytes}", "", 0, now
        )

    model = _fit(target, values, spec)
    earlier = [m for m in stored if m.boundary < target]
    if earlier:
        assert_boundary_extension(model, max(earlier, key=lambda m: m.boundary), values=values)
    _place(model, models_dir, values)
    return _status(target, "PLACED", "", model.sha256, model.n_rows, now)


def _fit(boundary: pd.Timestamp, values: MlTiltValues, spec: MlTiltJobSpec) -> MlTiltModel:
    strategy = FLOW_MOM_TOP20_ACCOUNT_UNIT
    base_spec, stress_spec = strategy_execution_specs()
    request = StrategyBacktestRequest(
        source_start=spec.source_start,
        evaluation_start=boundary - _SOURCE_WINDOW_PAD,
        evaluation_end=boundary + _SOURCE_WINDOW_PAD,
        strategy=strategy,
        initial_equity=_TRAIN_INITIAL_EQUITY,
        base_spec=base_spec,
        stress_spec=stress_spec,
        report_periods=(
            StrategyReportPeriod(
                label="ml_train", start=(boundary - _SOURCE_WINDOW_PAD).normalize(), end=boundary.normalize()
            ),
        ),
    )
    source = load_strategy_source(request, settlement_audit="training_1h")
    features = build_ml_tilt_features(source, strategy, base_spec, values)
    closes = source.hourly_panels["close"]
    funding_by_symbol = source.funding_by_symbol
    registry = settlement_registry_for_root(source.root)
    del source
    return train_gated_boundary_model(
        features,
        entry_marks=closes.shift(freq=_HOUR),
        funding_by_symbol=funding_by_symbol,
        hourly_close=closes,
        boundary=boundary,
        values=values,
        strategy=strategy,
        settlement_registry=registry,
    )


def _place(model: MlTiltModel, models_dir: Path, values: MlTiltValues) -> None:
    staging = models_dir / _STAGING_DIRNAME
    try:
        staged = save_model(model, staging)
        final = models_dir / staged.name
        if final.exists():
            raise DataIntegrityError(f"ml tilt model already present: {final.name}")
        os.replace(staged, final)
        try:
            load_model_set(models_dir, values=values)
        except DataIntegrityError:
            final.unlink(missing_ok=True)
            raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _rehearse(models_dir: Path, values: MlTiltValues, boundary: pd.Timestamp, spec: MlTiltJobSpec) -> MlTiltRehearsal:
    stored = {m.boundary: m for m in load_model_set(models_dir, values=values)}
    if boundary not in stored:
        raise DataIntegrityError(f"rehearse boundary {boundary.isoformat()} is not a stored model")
    earlier = [b for b in stored if b < boundary]
    predecessor = stored[max(earlier)] if earlier else None
    temp = models_dir / _STAGING_DIRNAME / f"rehearse-{uuid.uuid4().hex}"
    started = time.monotonic()
    gate = "PASS"
    sha256 = ""
    n_rows = 0
    try:
        model = _fit(boundary, values, spec)
        sha256, n_rows = model.sha256, model.n_rows
        if predecessor is not None:
            try:
                assert_boundary_extension(model, predecessor, values=values)
            except DataIntegrityError as exc:
                gate = f"REJECTED: {exc}"
        save_model(model, temp)
    except DataIntegrityError as exc:
        gate = f"REJECTED: {exc}"
    finally:
        shutil.rmtree(temp, ignore_errors=True)
        with contextlib.suppress(OSError):
            (models_dir / _STAGING_DIRNAME).rmdir()
    return MlTiltRehearsal(
        boundary=boundary,
        sha256=sha256,
        stored_sha256=stored[boundary].sha256,
        n_rows=n_rows,
        gate=gate,
        elapsed_s=time.monotonic() - started,
        max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * _KIB,
    )


def _ohlcv_data_end(root: Path) -> pd.Timestamp | None:
    """Exclusive end of the 1h source: last open bar plus one bar, read from the timestamp column only."""
    if not root.is_dir():
        return None
    latest: int | None = None
    for path in sorted(root.glob("*.parquet")):
        stamps = pd.read_parquet(path, columns=["timestamp"])["timestamp"]
        if not stamps.empty:
            top = int(stamps.max())
            latest = top if latest is None else max(latest, top)
    if latest is None:
        return None
    return pd.Timestamp(latest, unit="ms", tz="UTC") + _HOUR


def _mem_available_bytes() -> int:
    """MemAvailable from /proc/meminfo; zero when unreadable so that memory admission fails closed."""
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * _KIB
    except (OSError, ValueError, IndexError):
        return 0
    return 0


def _status(
    boundary: pd.Timestamp | None,
    state: MlTiltTrainState,
    reason: str,
    sha256: str,
    n_rows: int,
    at: pd.Timestamp,
) -> MlTiltTrainStatus:
    return MlTiltTrainStatus(boundary=boundary, state=state, reason=reason, sha256=sha256, n_rows=n_rows, at=at)
