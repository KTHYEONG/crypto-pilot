"""Wiring of the ml-train command: training receives the source planes and registry it needs."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

import src.cli.commands.backtest as backtest_mod
import src.core.instrument_settlements as settlements
import src.engine.strategy_backtest as strategy_backtest
import src.strategy.ml_tilt_training as ml_tilt_training
from src.strategy.store import EXAMPLE_STORE_ROOT, ml_tilt_values


def test_ml_train_hands_panels_and_registry_to_training(tmp_path: Path, monkeypatch, capsys) -> None:
    values = ml_tilt_values(EXAMPLE_STORE_ROOT)
    assert values is not None
    close = pd.DataFrame({"S00": [1.0, 2.0]}, index=pd.date_range("2025-01-01", periods=2, freq="h", tz="UTC"))
    funding = {"S00": pd.Series([0.0], index=pd.DatetimeIndex(["2025-01-01"], tz="UTC"))}
    registry = object()
    source = SimpleNamespace(
        hourly_panels={"close": close, "quote_vol": close, "taker_buy_quote": close},
        funding_by_symbol=funding,
        root=tmp_path,
    )
    seen: dict[str, object] = {}

    def fake_train(features, *, entry_marks, funding_by_symbol, hourly_close, until, out_dir, values, strategy, settlement_registry):
        seen.update(
            features=features, entry_marks=entry_marks, funding=funding_by_symbol, closes=hourly_close,
            out_dir=out_dir, registry=settlement_registry,
        )
        return [SimpleNamespace(boundary=pd.Timestamp("2025-01-02", tz="UTC"), sha256="abc123", n_rows=3, status="PLACED")]

    monkeypatch.setattr(backtest_mod, "refuse_example_store", lambda action: None)
    monkeypatch.setattr(backtest_mod, "ml_tilt_values", lambda: values)
    monkeypatch.setattr(strategy_backtest, "load_strategy_source", lambda request, settlement_audit: source)
    monkeypatch.setattr(strategy_backtest, "build_ml_tilt_features", lambda src, strategy, base, vals: "FEATURES")
    monkeypatch.setattr(settlements, "settlement_registry_for_root", lambda root: registry if root == tmp_path else None)
    monkeypatch.setattr(ml_tilt_training, "train_missing_boundaries", fake_train)

    args = argparse.Namespace(until="2025-01-02", out=tmp_path / "models", source_start=None, data_root=str(tmp_path))
    backtest_mod.run_ml_train_command(args)

    assert seen["features"] == "FEATURES"
    assert seen["funding"] is funding
    assert seen["closes"] is close
    assert seen["registry"] is registry
    assert seen["out_dir"] == tmp_path / "models"
    pd.testing.assert_frame_equal(seen["entry_marks"], close.shift(freq=pd.Timedelta(hours=1)))
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "2025-01-02T00:00:00+00:00 abc123 3 PLACED"
