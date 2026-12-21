"""Definition digest: model-free identity of the traded book, equal to the ML manifest definition."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.engine.strategy_backtest as run_mod
from src.strategy.ml_tilt import save_model, train_boundary_model
from src.strategy.release import ml_tilt_manifest, strategy_signal_digest
from src.strategy.risk_overlays import signal_digest_with_overlay
from src.strategy.store import EXAMPLE_STORE_ROOT, MlTiltValues, ml_tilt_values
from src.strategy.targets import FLOW_MOM_TOP20, FLOW_MOM_TOP20_ACCOUNT_UNIT

_SYMBOLS = ("AAAUSDT", "BBBUSDT", "CCCUSDT")


def _values() -> MlTiltValues:
    base = ml_tilt_values(EXAMPLE_STORE_ROOT)
    assert base is not None
    return dataclasses.replace(
        base, schedule_anchor=pd.Timestamp("2026-01-01", tz="UTC"), retrain_days=7, purge_days=2,
        feature_breadth=len(_SYMBOLS), min_train_rows=20, n_trees=5,
    )


def _model(boundary: pd.Timestamp, values: MlTiltValues):
    grid = pd.date_range(values.schedule_anchor - pd.Timedelta(days=100), boundary + pd.Timedelta(days=30), freq="D")
    index = pd.MultiIndex.from_product([grid, list(_SYMBOLS)], names=["decision", "symbol"])
    rng = np.random.default_rng(7)
    features = pd.DataFrame(rng.normal(size=(len(index), 2)), index=index, columns=["f0", "f1"])
    labels = pd.Series(rng.normal(size=len(index)), index=index)
    return train_boundary_model(features, labels, boundary, values=values)


@pytest.fixture
def values(monkeypatch) -> MlTiltValues:
    store_values = _values()
    monkeypatch.setattr(run_mod, "ml_tilt_values", lambda *a, **k: store_values)
    return store_values


@pytest.fixture
def one_model_dir(tmp_path: Path, values: MlTiltValues) -> Path:
    directory = tmp_path / "one"
    save_model(_model(values.schedule_anchor + pd.Timedelta(days=7), values), directory)
    return directory


def test_definition_matches_manifest(one_model_dir: Path, values: MlTiltValues) -> None:
    digest = run_mod.definition_signal_digest(FLOW_MOM_TOP20_ACCOUNT_UNIT, ml_tilt=True, risk_overlay_digest=None)
    assert digest == ml_tilt_manifest(one_model_dir, values)["ml_tilt_definition"]


def test_plain_definition_is_strategy_signal_digest() -> None:
    assert run_mod.definition_signal_digest(FLOW_MOM_TOP20, ml_tilt=False, risk_overlay_digest=None) == (
        strategy_signal_digest(FLOW_MOM_TOP20)
    )


def test_definition_ignores_models(tmp_path: Path, values: MlTiltValues, one_model_dir: Path) -> None:
    two_dir = tmp_path / "two"
    save_model(_model(values.schedule_anchor + pd.Timedelta(days=7), values), two_dir)
    save_model(_model(values.schedule_anchor + pd.Timedelta(days=14), values), two_dir)
    assert run_mod.ml_tilt_model_digest(FLOW_MOM_TOP20_ACCOUNT_UNIT, one_model_dir) != (
        run_mod.ml_tilt_model_digest(FLOW_MOM_TOP20_ACCOUNT_UNIT, two_dir)
    )
    one = run_mod.definition_signal_digest(FLOW_MOM_TOP20_ACCOUNT_UNIT, ml_tilt=True, risk_overlay_digest=None)
    two = run_mod.definition_signal_digest(FLOW_MOM_TOP20_ACCOUNT_UNIT, ml_tilt=True, risk_overlay_digest=None)
    assert one == two == ml_tilt_manifest(two_dir, values)["ml_tilt_definition"]


def test_overlay_changes_definition(one_model_dir: Path, values: MlTiltValues) -> None:
    bare = run_mod.definition_signal_digest(FLOW_MOM_TOP20_ACCOUNT_UNIT, ml_tilt=True, risk_overlay_digest=None)
    overlay = "a" * 64
    bound = run_mod.definition_signal_digest(FLOW_MOM_TOP20_ACCOUNT_UNIT, ml_tilt=True, risk_overlay_digest=overlay)
    assert bound != bare
    assert bound == signal_digest_with_overlay(ml_tilt_manifest(one_model_dir, values)["ml_tilt_definition"], overlay)
