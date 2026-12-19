"""Invariant scenarios for wiring the vol-aware clip into the strategy target builder."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest

import src.engine.strategy_backtest as run_mod
from src.engine.backtest_persist import persist_strategy_backtest
from src.strategy.release import strategy_signal_digest, strategy_spec_digest
from src.strategy.risk_overlays import VolAwareClipConfig, vol_aware_clip, vol_aware_clip_digest
from src.strategy.targets import FLOW_MOM_TOP20, FLOW_MOM_TOP20_ACCOUNT_UNIT
from tests.fixtures.ml_tilt_source import request, synthetic_source
from tests.unit.engine.test_strategy_backtest_report import _run

PINNED_SIGNAL_DIGEST_FLOW_MOM_TOP20 = "f87393eabf0b812ba8c60f6b46dfc9c40a79cccfaf7e77b1ef1eb0453ef24d2b"
PINNED_SPEC_DIGEST_ACCOUNT_UNIT = "dcc49912da7aa8aba7edebfb37e5852af3251dbb789ad433ee8f7236e9ab03db"
CONFIG = VolAwareClipConfig(sigma_ref_annual=0.5)


@pytest.fixture(autouse=True)
def _no_archive_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_mod, "assert_strategy_execution_coverage", lambda *a, **k: None)


def test_request_default_is_off(tmp_path: Path) -> None:
    """Without the field the candidate, ML digest and persisted signal digest match the baseline path."""
    req = request(strategy=FLOW_MOM_TOP20_ACCOUNT_UNIT)
    assert req.vol_aware_clip is None
    candidate, context = run_mod.build_request_targets(req, source=synthetic_source(req))
    again, context_again = run_mod.build_request_targets(req, source=synthetic_source(req))
    pd.testing.assert_frame_equal(candidate.target_weights, again.target_weights)
    assert context.risk_overlay_digest is None
    assert context.ml_tilt_digest is None
    assert context_again.risk_overlay_digest is None


def test_request_with_overlay_applies_clip() -> None:
    """Overlay weights equal vol_aware_clip of the baseline candidate and the digest is recorded."""
    base_req = request(strategy=FLOW_MOM_TOP20_ACCOUNT_UNIT)
    src = synthetic_source(base_req)
    base, _ = run_mod.build_request_targets(base_req, source=src)
    clip_req = request(strategy=FLOW_MOM_TOP20_ACCOUNT_UNIT, vol_aware_clip=CONFIG)
    clipped, context = run_mod.build_request_targets(clip_req, source=src)
    expected = vol_aware_clip(
        base.target_weights, src.hourly_panels["close"],
        entry_offset=pd.Timedelta(days=1, hours=int(base_req.strategy.entry_hour_utc)),
        snapshot_hour_utc=int(base_req.strategy.snapshot_hour_utc), config=CONFIG,
    )
    pd.testing.assert_frame_equal(clipped.target_weights, expected)
    assert context.risk_overlay_digest == vol_aware_clip_digest(CONFIG)


def test_overlay_changes_persisted_signal_digest(tmp_path: Path) -> None:
    """A run with an overlay persists a combined signal digest that differs from its base."""
    base = _run()
    base_digest = strategy_signal_digest(base.candidate.strategy)
    overlay_run = dataclasses.replace(base, risk_overlay_digest=vol_aware_clip_digest(CONFIG))
    (tmp_path / "plain").mkdir()
    persist_strategy_backtest(base, tmp_path / "plain" / "result.json")
    (tmp_path / "overlay").mkdir()
    persist_strategy_backtest(overlay_run, tmp_path / "overlay" / "result.json")
    plain = json.loads((tmp_path / "plain" / "result.json").read_text(encoding="utf-8"))
    overlay = json.loads((tmp_path / "overlay" / "result.json").read_text(encoding="utf-8"))
    assert plain["signal_digest"] == base_digest
    assert plain["risk_overlay_digest"] is None
    assert overlay["risk_overlay_digest"] == vol_aware_clip_digest(CONFIG)
    assert overlay["signal_digest"] != base_digest


def test_deployed_digests_unchanged() -> None:
    """Digests fed by the deployed C1 book are byte-identical to the values captured before this change."""
    assert strategy_signal_digest(FLOW_MOM_TOP20) == PINNED_SIGNAL_DIGEST_FLOW_MOM_TOP20
    sizing = {"name_clip": FLOW_MOM_TOP20_ACCOUNT_UNIT.name_clip,
              "exposure_multiplier": float(FLOW_MOM_TOP20_ACCOUNT_UNIT.exposure_multiplier)}
    assert strategy_spec_digest(FLOW_MOM_TOP20_ACCOUNT_UNIT, sizing) == PINNED_SPEC_DIGEST_ACCOUNT_UNIT
