"""ML tilt history sync operator handler: capacity and gap exit codes, and the report JSON line."""

from __future__ import annotations

import argparse
import json

import pytest

import src.cli.commands.ml_history as ml_history_cli
from src.market_data.ml_history import MlHistoryCapacityError, MlHistoryGapError, MlHistorySyncReport


def test_history_sync_maps_capacity_and_gap_exit_codes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    args = argparse.Namespace(source_root="s", store_root="t")

    def capacity(*_a: object, **_k: object) -> None:
        raise MlHistoryCapacityError("over cap")

    monkeypatch.setattr(ml_history_cli, "sync_ml_history", capacity)
    with pytest.raises(SystemExit) as capacity_exit:
        ml_history_cli.run_ml_history_sync_command(args)
    assert capacity_exit.value.code == 4

    def gap(*_a: object, **_k: object) -> None:
        raise MlHistoryGapError("pruned")

    monkeypatch.setattr(ml_history_cli, "sync_ml_history", gap)
    with pytest.raises(SystemExit) as gap_exit:
        ml_history_cli.run_ml_history_sync_command(args)
    assert gap_exit.value.code == 5
    assert "gap" in capsys.readouterr().err


def test_history_sync_prints_report_json(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    report = MlHistorySyncReport(
        symbols=2, appended_rows=5, new_symbols=("AAAUSDT",), overlap_mismatches=0, store_bytes=9
    )
    monkeypatch.setattr(ml_history_cli, "sync_ml_history", lambda *_a, **_k: report)

    ml_history_cli.run_ml_history_sync_command(argparse.Namespace(source_root="s", store_root="t"))

    parsed = json.loads(capsys.readouterr().out)
    assert parsed == {
        "symbols": 2,
        "appended_rows": 5,
        "new_symbols": ["AAAUSDT"],
        "overlap_mismatches": 0,
        "store_bytes": 9,
    }
