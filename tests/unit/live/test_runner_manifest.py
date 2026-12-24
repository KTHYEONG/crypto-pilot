"""Run-manifest compatibility across the strategy rename (spec 38 part 3)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.common.errors import DataIntegrityError

from tests.unit.live.test_runner import _seed_run_cycle_artifact


def _manifest_path(tmp_path: Path, record_run_id: str) -> Path:
    return tmp_path / "data" / "state" / "runs" / record_run_id / "run_manifest.json"


def test_legacy_paper_manifest_accepted_and_upgraded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pre-rename paper manifest (legacy id, current everything else) upgrades in place."""
    import src.live.runner as runner_mod

    record_run_id = "frozen_top20_v2_repeg_fillcap_20261002"
    settings, _, _, now = _seed_run_cycle_artifact(tmp_path, monkeypatch, record_run_id)
    manifest = runner_mod._current_run_manifest(settings, now)
    manifest["strategy_id"] = "frozen_mhs_top20_v2"
    path = _manifest_path(tmp_path, record_run_id)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    runner_mod._assert_run_manifest_compatible(settings)

    upgraded = json.loads(path.read_text(encoding="utf-8"))
    assert upgraded["strategy_id"] == "flow_mom_top20"
    for key, value in manifest.items():
        if key == "strategy_id":
            continue
        assert upgraded[key] == value


def test_different_strategy_still_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A manifest naming another strategy fails closed with a strategy_id mismatch."""
    import src.live.runner as runner_mod
    from src.common.errors import DataIntegrityError

    record_run_id = "flow_mom_top40_control_probe"
    settings, _, _, now = _seed_run_cycle_artifact(tmp_path, monkeypatch, record_run_id)
    manifest = runner_mod._current_run_manifest(settings, now)
    manifest["strategy_id"] = "flow_mom_top40_control"
    path = _manifest_path(tmp_path, record_run_id)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    with pytest.raises(DataIntegrityError, match=r"run manifest mismatch key=strategy_id"):
        runner_mod._assert_run_manifest_compatible(settings)


def test_unresolvable_stored_id_still_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-string or unknown stored id never resolves; the manifest mismatches."""
    import src.live.runner as runner_mod
    from src.common.errors import DataIntegrityError

    record_run_id = "unresolvable_probe"
    settings, _, _, now = _seed_run_cycle_artifact(tmp_path, monkeypatch, record_run_id)
    path = _manifest_path(tmp_path, record_run_id)
    for stored in (123, "no_such_strategy"):
        manifest = runner_mod._current_run_manifest(settings, now)
        manifest["strategy_id"] = stored
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        with pytest.raises(DataIntegrityError, match=r"run manifest mismatch key=strategy_id"):
            runner_mod._assert_run_manifest_compatible(settings)


def _ml_manifest(definition: str, models: list[list[str]]) -> dict:
    return {"ml_tilt_digest": f"{definition}:{len(models)}:{models[-1][1] if models else ''}",
            "ml_tilt_definition": definition, "ml_tilt_models": models}


def _seed_ml_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run_id: str, first: dict):
    import src.live.runner as runner_mod
    import src.live.strategy_book as strategy_book

    monkeypatch.setattr(strategy_book, "live_ml_tilt_manifest", lambda _dir: first)
    settings, _, _, now = _seed_run_cycle_artifact(tmp_path, monkeypatch, run_id)
    settings.ml_tilt_model_dir = str(tmp_path / "ml_tilt")
    path = _manifest_path(tmp_path, run_id)
    path.write_text(json.dumps(runner_mod._current_run_manifest(settings, now), sort_keys=True), encoding="utf-8")
    return settings, path


def test_manifest_ml_digest_mismatch_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.live.runner as runner_mod
    import src.live.strategy_book as strategy_book

    a = [["2026-09-25", "sha-a"]]
    settings, _ = _seed_ml_run(tmp_path, monkeypatch, "flow_mom_ml_digest_20261108", _ml_manifest("def-1", a))
    for current in (
        _ml_manifest("def-2", [*a, ["2026-12-25", "sha-b"]]),      # definition changed
        _ml_manifest("def-1", [["2026-09-25", "sha-x"]]),           # model replaced
        _ml_manifest("def-1", [["2026-12-25", "sha-b"]]),           # model removed
    ):
        monkeypatch.setattr(strategy_book, "live_ml_tilt_manifest", lambda _dir, c=current: c)
        with pytest.raises(DataIntegrityError, match="ml_tilt_digest"):
            runner_mod._assert_run_manifest_compatible(settings)


def test_manifest_accepts_appended_boundary_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.live.runner as runner_mod
    import src.live.strategy_book as strategy_book

    a = [["2026-09-25", "sha-a"]]
    settings, path = _seed_ml_run(tmp_path, monkeypatch, "flow_mom_ml_append_20261108", _ml_manifest("def-1", a))
    grown = _ml_manifest("def-1", [*a, ["2026-12-25", "sha-b"]])
    monkeypatch.setattr(strategy_book, "live_ml_tilt_manifest", lambda _dir: grown)
    runner_mod._assert_run_manifest_compatible(settings)
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["ml_tilt_digest"] == grown["ml_tilt_digest"]
    assert stored["ml_tilt_models"] == grown["ml_tilt_models"]
    assert stored["ml_tilt_definition"] == "def-1"


def test_manifest_legacy_without_ml_key_ok_when_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.live.runner as runner_mod

    record_run_id = "flow_mom_legacy_ml_key_20261108"
    settings, _, _, now = _seed_run_cycle_artifact(tmp_path, monkeypatch, record_run_id)
    manifest = runner_mod._current_run_manifest(settings, now)
    manifest.pop("ml_tilt_digest")
    path = _manifest_path(tmp_path, record_run_id)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    runner_mod._assert_run_manifest_compatible(settings)


def test_check_is_read_only_and_returns_appended_update(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.live.runner as runner_mod
    import src.live.strategy_book as strategy_book

    a = [["2026-09-25", "sha-a"]]
    settings, path = _seed_ml_run(tmp_path, monkeypatch, "flow_mom_ml_check_20261108", _ml_manifest("def-1", a))
    grown = _ml_manifest("def-1", [*a, ["2026-12-25", "sha-b"]])
    monkeypatch.setattr(strategy_book, "live_ml_tilt_manifest", lambda _dir: grown)
    before = path.read_bytes()

    updated = runner_mod.check_run_manifest_compatible(settings)

    assert updated is not None
    assert updated["ml_tilt_digest"] == grown["ml_tilt_digest"]
    assert updated["ml_tilt_models"] == grown["ml_tilt_models"]
    assert path.read_bytes() == before


def test_check_rejects_digest_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.live.runner as runner_mod
    import src.live.strategy_book as strategy_book

    a = [["2026-09-25", "sha-a"]]
    settings, _ = _seed_ml_run(tmp_path, monkeypatch, "flow_mom_ml_check_reject_20261108", _ml_manifest("def-1", a))
    monkeypatch.setattr(strategy_book, "live_ml_tilt_manifest", lambda _dir: _ml_manifest("def-2", a))

    with pytest.raises(DataIntegrityError, match=r"run manifest mismatch key=ml_tilt_digest"):
        runner_mod.check_run_manifest_compatible(settings)


def test_check_none_without_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.live.runner as runner_mod

    settings, _, _, _ = _seed_run_cycle_artifact(tmp_path, monkeypatch, "flow_mom_check_absent_20261108")

    assert runner_mod.check_run_manifest_compatible(settings) is None


def test_guard_value_added_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A manifest predating the short guard key accepts the current value once; any later change fails closed."""
    import src.live.runner as runner_mod

    record_run_id = "frozen_top20_v2_guard_added_20261224"
    settings, _, _, now = _seed_run_cycle_artifact(tmp_path, monkeypatch, record_run_id)
    manifest = runner_mod._current_run_manifest(settings, now)
    del manifest["short_guard_loss_fraction"]
    path = _manifest_path(tmp_path, record_run_id)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    runner_mod._assert_run_manifest_compatible(settings)

    upgraded = json.loads(path.read_text(encoding="utf-8"))
    assert upgraded["short_guard_loss_fraction"] == settings.short_guard_loss_fraction
    assert upgraded["short_guard_effective_from"]

    upgraded["short_guard_loss_fraction"] = 0.2
    path.write_text(json.dumps(upgraded, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(DataIntegrityError, match=r"run manifest mismatch key=short_guard_loss_fraction"):
        runner_mod._assert_run_manifest_compatible(settings)
