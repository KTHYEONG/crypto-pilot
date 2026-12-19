"""Invariant guards for the C2 paper follower: settings gates, primary wait, overlay and haircut wiring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from src.common.errors import DataIntegrityError
from src.core.panel import load_base_panel
from src.live import scheduler
from src.live.scheduler import write_heartbeat
from src.live.settings import ExecutionMode, LiveSettings
from src.live.strategy_book import build_live_strategy_book
from src.strategy.risk_overlays import VolAwareClipConfig, vol_aware_clip, vol_aware_clip_digest
from src.strategy.sizing import account_growth_policy
from src.strategy.targets import FLOW_MOM_TOP20
from tests.unit.live.test_strategy_book import _SYMBOLS, _write_panel

_TARGET = pd.Timestamp("2026-12-20", tz="UTC")
_PREV = pd.Timestamp("2026-12-19", tz="UTC")
_RUN = "flow_mom_c2_volclip_k075_paper_20261220"


def _follower(tmp_path: Path, **overrides: object) -> LiveSettings:
    values: dict[str, object] = {
        "mode": "paper",
        "daemon_role": "follower",
        "record_run_id": _RUN,
        "primary_heartbeat_path": str(tmp_path / "primary_hb.json"),
        "heartbeat_path": str(tmp_path / "c2_hb.json"),
    }
    values.update(overrides)
    return LiveSettings(**values)


def test_settings_defaults_equal_primary_production_behavior() -> None:
    settings = LiveSettings()
    assert settings.daemon_role == "primary"
    assert settings.vol_aware_clip_ref is None
    assert settings.kelly_mean_haircut is None
    assert settings.follower_wait_max_s == 3600.0
    assert settings.follower_poll_s == 30.0


@pytest.mark.parametrize("mode", ["shadow", "live_testnet"])
def test_follower_requires_paper_mode(tmp_path: Path, mode: str) -> None:
    with pytest.raises(ValidationError, match="requires mode='paper'"):
        _follower(tmp_path, mode=mode)


@pytest.mark.parametrize("missing", ["record_run_id", "primary_heartbeat_path"])
def test_follower_requires_run_id_and_primary_heartbeat(tmp_path: Path, missing: str) -> None:
    with pytest.raises(ValidationError, match=missing):
        _follower(tmp_path, **{missing: None})


def test_follower_heartbeat_must_differ_from_primary(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="must differ"):
        _follower(tmp_path, heartbeat_path=str(tmp_path / "primary_hb.json"))


def test_follower_forces_shared_side_effects_off(tmp_path: Path) -> None:
    settings = _follower(
        tmp_path,
        exec_depth_capture_enabled=True, recorder_watch_enabled=True,
        funding_prefetch_enabled=True, deadman_ping_url="https://hc.example/ping",
    )
    assert settings.exec_depth_capture_enabled is False
    assert settings.recorder_watch_enabled is False
    assert settings.funding_prefetch_enabled is False
    assert settings.deadman_ping_url is None


@pytest.mark.parametrize("bad", [-0.1, 1.0, float("nan"), float("inf")])
def test_haircut_outside_unit_range_rejected(bad: float) -> None:
    with pytest.raises(ValidationError):
        LiveSettings(kelly_mean_haircut=bad)


def test_haircut_quarter_accepted() -> None:
    assert LiveSettings(kelly_mean_haircut=0.25).kelly_mean_haircut == 0.25


@pytest.mark.parametrize("field", ["follower_wait_max_s", "follower_poll_s"])
@pytest.mark.parametrize("bad", [0.0, -1.0, float("inf")])
def test_follower_timing_must_be_positive_finite(field: str, bad: float) -> None:
    with pytest.raises(ValidationError):
        LiveSettings(**{field: bad})


def _write_primary(path: Path, *, decision_time: pd.Timestamp, stage: str, status: str) -> None:
    write_heartbeat(
        path, decision_time=decision_time, status=status, attempts=0, consecutive_halts=0,
        now=decision_time, stage=stage,
    )


def test_follower_waits_for_primary_refresh_then_returns(tmp_path: Path) -> None:
    primary = tmp_path / "primary_hb.json"
    settings = _follower(tmp_path)
    _write_primary(primary, decision_time=_PREV, stage="idle", status="COMPLETE")
    states = iter([
        lambda: _write_primary(primary, decision_time=_TARGET, stage="refresh", status="RUNNING"),
        lambda: _write_primary(primary, decision_time=_TARGET, stage="signal", status="RUNNING"),
    ])
    sleeps: list[float] = []

    def sleep_fn(seconds: float) -> None:
        sleeps.append(seconds)
        next(states)()

    scheduler._await_primary_refresh(settings, _TARGET, sleep_fn=sleep_fn, monotonic_fn=lambda: 0.0)
    assert sleeps == [settings.follower_poll_s, settings.follower_poll_s]


def test_follower_rejects_primary_halt_after_timeout(tmp_path: Path) -> None:
    primary = tmp_path / "primary_hb.json"
    settings = _follower(tmp_path, follower_wait_max_s=90.0, follower_poll_s=30.0)
    _write_primary(primary, decision_time=_TARGET, stage="idle", status="HALT")
    clock = {"now": 0.0}

    def sleep_fn(seconds: float) -> None:
        clock["now"] += seconds

    with pytest.raises(DataIntegrityError, match="not finished"):
        scheduler._await_primary_refresh(settings, _TARGET, sleep_fn=sleep_fn, monotonic_fn=lambda: clock["now"])


def test_follower_treats_missing_primary_heartbeat_as_not_ready(tmp_path: Path) -> None:
    assert scheduler._primary_refresh_finished(None, _TARGET) is False
    assert scheduler._primary_refresh_finished({"status": "RUNNING", "stage": "signal"}, _TARGET) is False


def test_follower_proceeds_once_primary_has_moved_past_target() -> None:
    later = {"decision_time": (_TARGET + pd.Timedelta(days=1)).isoformat(), "status": "HALT", "stage": "idle"}
    assert scheduler._primary_refresh_finished(later, _TARGET) is True
    earlier = {"decision_time": _PREV.isoformat(), "status": "COMPLETE", "stage": "idle"}
    assert scheduler._primary_refresh_finished(earlier, _TARGET) is False


def test_prune_resolution_skips_for_follower_and_keeps_primary_default(tmp_path: Path) -> None:
    follower_prune = scheduler._resolve_prune_fn(_follower(tmp_path), None)
    assert follower_prune() is None
    assert scheduler._resolve_prune_fn(LiveSettings(), None) is scheduler._default_data_prune
    injected = lambda: None  # noqa: E731
    assert scheduler._resolve_prune_fn(_follower(tmp_path), injected) is injected


def test_follower_skips_shared_writers_by_default_wiring(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def forbidden(*_args: object) -> None:
        raise AssertionError("shared writer called by follower")

    monkeypatch.setattr(scheduler, "_default_venue_capture", forbidden)
    monkeypatch.setattr(scheduler, "_default_funding_prefetch", forbidden)
    fns = scheduler.default_step_fns(_follower(tmp_path), tmp_path / "w.parquet")
    assert fns["venue"](_TARGET) is None
    assert fns["prefetch"](_TARGET) is None


def test_follower_strategy_step_receives_overlay_and_haircut(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from src.live import strategy_signal

    seen: dict[str, object] = {}

    def fake_step(*_args: object, **kwargs: object) -> str:
        seen.update(kwargs)
        return "ok"

    monkeypatch.setattr(strategy_signal, "run_strategy_signal_step", fake_step)
    monkeypatch.setattr(scheduler, "NON_CRYPTO_SYMBOLS_PATH", tmp_path / "non_crypto.json")
    (tmp_path / "non_crypto.json").write_text(json.dumps({"symbols": []}), encoding="utf-8")
    monkeypatch.setattr("src.live.runner._assert_run_manifest_compatible", lambda _s: None)
    settings = _follower(tmp_path, vol_aware_clip_ref=3.0, kelly_mean_haircut=0.25)
    scheduler._default_strategy_step(_TARGET, settings, tmp_path / "w.parquet")
    assert seen["vol_aware_clip"] == VolAwareClipConfig(sigma_ref_annual=3.0)
    assert seen["kelly_mean_haircut"] == 0.25


def test_haircut_policy_replace_changes_only_mean_haircut() -> None:
    base = account_growth_policy()
    assert base.mean_haircut == pytest.approx(0.5)
    from dataclasses import replace

    half_k = replace(base, mean_haircut=0.25)
    assert half_k.mean_haircut == 0.25
    assert half_k.exposure_max == base.exposure_max


def test_live_book_overlay_equals_research_clip_of_plain_book(tmp_path: Path) -> None:
    start, end = _write_panel(tmp_path, _SYMBOLS)
    config = VolAwareClipConfig(sigma_ref_annual=0.2)
    plain = build_live_strategy_book(tmp_path, _SYMBOLS, panel_start=start, panel_end=end)
    overlaid = build_live_strategy_book(tmp_path, _SYMBOLS, panel_start=start, panel_end=end, vol_aware_clip=config)
    panel = load_base_panel(
        str(tmp_path / "ohlcv"), "1h", ("close",), start, end - pd.Timedelta(hours=1),
        partition="all", selection_mode="causal_history",
    )
    close_c = panel["close"][list(_SYMBOLS)].astype("float64")
    entries = plain.unit_weights.set_axis(plain.unit_weights.index + pd.Timedelta(days=1))
    expected = vol_aware_clip(
        entries, close_c,
        entry_offset=pd.Timedelta(days=1, hours=int(FLOW_MOM_TOP20.entry_hour_utc)),
        snapshot_hour_utc=int(FLOW_MOM_TOP20.snapshot_hour_utc), config=config,
    )
    expected.index = expected.index - pd.Timedelta(days=1)
    np.testing.assert_allclose(
        overlaid.unit_weights.to_numpy(), expected.loc[overlaid.unit_weights.index].to_numpy(), rtol=1e-12, atol=1e-15,
    )
    assert not np.allclose(overlaid.unit_weights.to_numpy(), plain.unit_weights.loc[overlaid.unit_weights.index].to_numpy())
    assert overlaid.risk_overlay_digest == vol_aware_clip_digest(config)
    assert plain.risk_overlay_digest is None


def test_follower_alerts_are_prefixed_with_run_id(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from src.live import alerting

    captured: dict[str, object] = {}

    class FakeOutbox:
        @classmethod
        def from_settings(cls, *_args: object) -> FakeOutbox:
            return cls()

        def enqueue(self, **kwargs: object) -> bool:
            captured.update(kwargs)
            return False

    monkeypatch.setattr("src.live.alert_outbox.AlertOutbox", FakeOutbox)
    monkeypatch.setattr(alerting, "_configured_channels", lambda _s: frozenset())
    settings = _follower(tmp_path)
    alerting.dispatch_alert(
        settings, event="halt_streak", detail="x", decision_time=_TARGET, dedupe_key="k", now=_TARGET,
    )
    assert str(captured["detail"]).startswith(f"[{_RUN}] ")
    assert str(captured["dedupe_key"]).startswith(f"{_RUN}:")


def test_primary_alerts_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.live import alerting

    captured: dict[str, object] = {}

    class FakeOutbox:
        @classmethod
        def from_settings(cls, *_args: object) -> FakeOutbox:
            return cls()

        def enqueue(self, **kwargs: object) -> bool:
            captured.update(kwargs)
            return False

    monkeypatch.setattr("src.live.alert_outbox.AlertOutbox", FakeOutbox)
    monkeypatch.setattr(alerting, "_configured_channels", lambda _s: frozenset())
    alerting.dispatch_alert(
        LiveSettings(), event="halt_streak", detail="x", decision_time=_TARGET, dedupe_key="k", now=_TARGET,
    )
    assert captured["detail"] == "x"
    assert captured["dedupe_key"] == "k"


def test_settings_mode_enum_is_paper_for_follower(tmp_path: Path) -> None:
    assert _follower(tmp_path).mode is ExecutionMode.PAPER
