"""Comparison preregistration: append-only, freshness proven by the holdout journal."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.common.errors import DataIntegrityError
from src.evaluation.compare import ComparisonCriteria
from src.evaluation.comparison_prereg import (
    ComparisonPrereg,
    comparison_prereg_path,
    load_comparison_prereg,
    register_comparison,
)
from src.evaluation.holdout import record_holdout_look
from src.strategy.release import releases_dir

BASE_DIGEST = "b" * 64
CAND_DIGEST = "c" * 64
SPLIT = pd.Timestamp("2026-01-01", tz="UTC")
CRITERIA = ComparisonCriteria(
    alpha=0.05, mdd_margin=0.05, min_reference_days=30, min_test_days=30, min_year_days=30, max_losing_years=0,
)


def _journal(root: Path) -> Path:
    return releases_dir(root) / "flow_mom.holdout.jsonl"


def _prereg(**overrides) -> ComparisonPrereg:
    fields = {
        "name": "sizing_c2",
        "strategy_id": "flow_mom_top20",
        "criteria": CRITERIA,
        "baseline_definition_digest": BASE_DIGEST,
        "candidate_definition_digest": CAND_DIGEST,
        "allowed_policy_diff": ("mean_haircut",),
        "baseline_policy": {"mean_haircut": 0.5},
        "candidate_policy": {"mean_haircut": 0.25},
        "candidate_model_prefix": (("2026-09-25T00:00:00+00:00", "a" * 64),),
        "split": SPLIT,
        "test_end": SPLIT + pd.Timedelta(days=90),
        "registered_at": pd.Timestamp.now(tz="UTC"),
    }
    fields.update(overrides)
    return ComparisonPrereg(**fields)


def _look(root: Path, digest: str, window: tuple[str, str]) -> None:
    record_holdout_look(
        "flow_mom_top20", "s" * 64,
        (pd.Timestamp(window[0]), pd.Timestamp(window[1])),
        path=_journal(root), signal_digest=digest, definition_digest=digest,
    )


def test_register_then_load_roundtrip(tmp_path) -> None:
    prereg = _prereg()
    path = register_comparison(prereg, root=tmp_path)
    assert path == comparison_prereg_path("sizing_c2", root=tmp_path)
    loaded = load_comparison_prereg(path)
    assert loaded == prereg
    assert loaded.digest == prereg.digest


def test_register_refuses_overwrite(tmp_path) -> None:
    register_comparison(_prereg(), root=tmp_path)
    path = comparison_prereg_path("sizing_c2", root=tmp_path)
    before = path.read_bytes()
    with pytest.raises(DataIntegrityError):
        register_comparison(_prereg(), root=tmp_path)
    assert path.read_bytes() == before


def test_stale_when_candidate_looked_first(tmp_path) -> None:
    _look(tmp_path, CAND_DIGEST, ("2026-02-01T00:00:00+00:00", "2026-03-01T00:00:00+00:00"))
    with pytest.raises(DataIntegrityError, match="stale"):
        register_comparison(_prereg(), root=tmp_path)
    assert not comparison_prereg_path("sizing_c2", root=tmp_path).exists()


def test_fresh_when_only_baseline_looked(tmp_path) -> None:
    _look(tmp_path, BASE_DIGEST, ("2026-02-01T00:00:00+00:00", "2026-03-01T00:00:00+00:00"))
    assert register_comparison(_prereg(), root=tmp_path).exists()


def test_fresh_when_look_precedes_split_only(tmp_path) -> None:
    _look(tmp_path, CAND_DIGEST, ("2025-10-01T00:00:00+00:00", "2025-12-31T00:00:00+00:00"))
    assert register_comparison(_prereg(), root=tmp_path).exists()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(extra=1),
        lambda d: d.pop("split"),
        lambda d: d.update(baseline_definition_digest="XYZ"),
        lambda d: d.update(candidate_definition_digest=d["baseline_definition_digest"]),
        lambda d: d.update(allowed_policy_diff=["b", "a"]),
        lambda d: d.update(allowed_policy_diff="mean_haircut"),
        lambda d: d.update(split=12),
        lambda d: d.update(split="not-a-date"),
        lambda d: d.update(registered_at="2026-01-01T00:00:00"),
        lambda d: d.update(criteria={"alpha": 0.05}),
    ],
)
def test_strict_keys_and_hex(tmp_path, mutate) -> None:
    path = register_comparison(_prereg(), root=tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    mutate(raw)
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(DataIntegrityError):
        load_comparison_prereg(path)


@pytest.mark.parametrize(
    "overrides",
    [
        {"name": "Bad Name"},
        {"strategy_id": ""},
        {"criteria": {"alpha": 0.05}},
        {"baseline_definition_digest": "B" * 64},
        {"allowed_policy_diff": ("b", "a")},
        {"allowed_policy_diff": ("",)},
        {"split": pd.Timestamp("2026-01-01")},
        {"split": pd.NaT},
        {"registered_at": "2026-01-01T00:00:00+00:00"},
    ],
)
def test_invalid_fields_rejected(overrides) -> None:
    with pytest.raises(DataIntegrityError):
        _prereg(**overrides)


def test_invalid_name_has_no_path(tmp_path) -> None:
    with pytest.raises(DataIntegrityError, match="name"):
        comparison_prereg_path("Bad/Name", root=tmp_path)


def test_load_fails_closed_on_unreadable_or_non_object(tmp_path) -> None:
    with pytest.raises(DataIntegrityError, match="unreadable"):
        load_comparison_prereg(tmp_path / "absent.json")
    not_object = tmp_path / "list.json"
    not_object.write_text("[]", encoding="utf-8")
    with pytest.raises(DataIntegrityError, match="keys mismatch"):
        load_comparison_prereg(not_object)


def test_candidate_look_without_recorded_at_is_unprovable(tmp_path) -> None:
    journal = _journal(tmp_path)
    journal.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "strategy_id": "flow_mom_top20", "spec_digest": "s" * 64, "signal_digest": CAND_DIGEST, "definition_digest": CAND_DIGEST,
        "window_start": "2026-02-01T00:00:00+00:00", "window_end": "2026-03-01T00:00:00+00:00",
        "purpose": "evaluation",
    }
    journal.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(DataIntegrityError, match="freshness unprovable"):
        register_comparison(_prereg(), root=tmp_path)


def _account(strategy_id: str, digest: str, haircut: float = 0.25):
    from src.evaluation.compare import AccountRun

    index = pd.date_range("2025-01-01", periods=730, freq="D", tz="UTC")
    return AccountRun(
        run_id=f"run-{digest[:4]}", account_sha256="a" * 64, daily_sha256="d" * 64, strategy_id=strategy_id, signal_digest=digest,
        definition_digest=digest, returns=pd.Series(0.001, index=index), capital=1000.0, execution={"mode": "maker"}, policy={"kind": "growth", "mean_haircut": haircut},
        evaluation_start=index[0], evaluation_end=index[-1] + pd.Timedelta(days=1),
        design_data_cutoff=SPLIT, liquidated=False,
    )


def test_compare_with_prereg_refuses_out_of_store_copy(tmp_path) -> None:
    from src.evaluation.comparison_prereg import compare_with_prereg

    path = register_comparison(_prereg(), root=tmp_path / "store")
    copy = tmp_path / "elsewhere.json"
    copy.write_bytes(path.read_bytes())
    with pytest.raises(DataIntegrityError, match="registered store record"):
        compare_with_prereg(copy, _account("flow_mom_top20", BASE_DIGEST, 0.5), _account("flow_mom_top20", CAND_DIGEST),
                            root=tmp_path / "store")


def test_compare_with_prereg_refuses_other_strategy(tmp_path) -> None:
    from src.evaluation.comparison_prereg import compare_with_prereg

    path = register_comparison(_prereg(), root=tmp_path)
    with pytest.raises(DataIntegrityError, match="preregistered strategy"):
        compare_with_prereg(path, _account("flow_mom_top40_control", BASE_DIGEST, 0.5),
                            _account("flow_mom_top40_control", CAND_DIGEST), root=tmp_path)


def test_compare_with_prereg_sets_prereg_digest(tmp_path) -> None:
    from src.evaluation.comparison_prereg import compare_with_prereg

    path = register_comparison(_prereg(), root=tmp_path)
    prereg, result = compare_with_prereg(
        path, _account("flow_mom_top20", BASE_DIGEST, 0.5), _account("flow_mom_top20", CAND_DIGEST), root=tmp_path,
    )
    assert result.prereg_digest == prereg.digest
    assert not list(path.parent.glob("*.tmp"))


def test_compare_with_prereg_refuses_unpinned_policy_value(tmp_path) -> None:
    from src.evaluation.comparison_prereg import compare_with_prereg

    path = register_comparison(_prereg(), root=tmp_path)
    with pytest.raises(DataIntegrityError, match="mean_haircut differs from the preregistered value"):
        compare_with_prereg(path, _account("flow_mom_top20", BASE_DIGEST, 0.5),
                            _account("flow_mom_top20", CAND_DIGEST, 0.3), root=tmp_path)


@pytest.mark.parametrize("pinned", [{}, {"mean_haircut": 0.25, "exposure_max": 2.0}, {"mean_haircut": True}])
def test_candidate_policy_must_pin_allowed_keys(pinned) -> None:
    with pytest.raises(DataIntegrityError, match="candidate_policy"):
        _prereg(candidate_policy=pinned)


def test_legacy_strategy_alias_rejected() -> None:
    with pytest.raises(DataIntegrityError, match="canonical strategy id"):
        _prereg(strategy_id="frozen_mhs_top20_v2")


def test_post_registration_look_required_when_asked(tmp_path) -> None:
    from src.evaluation.comparison_prereg import compare_with_prereg

    path = register_comparison(_prereg(), root=tmp_path)
    accounts = (_account("flow_mom_top20", BASE_DIGEST, 0.5), _account("flow_mom_top20", CAND_DIGEST))
    _look(tmp_path, CAND_DIGEST, ("2025-06-01T00:00:00+00:00", "2025-12-01T00:00:00+00:00"))
    _look(tmp_path, CAND_DIGEST, ("2026-02-01T00:00:00+00:00", "2026-03-01T00:00:00+00:00"))
    with pytest.raises(DataIntegrityError, match="no journaled candidate look"):
        compare_with_prereg(path, *accounts, root=tmp_path, require_post_registration_look=True)
    _look(tmp_path, BASE_DIGEST, ("2026-01-01T00:00:00+00:00", "2026-04-01T00:00:00+00:00"))
    _look(tmp_path, CAND_DIGEST, ("2026-01-01T00:00:00+00:00", "2026-04-01T00:00:00+00:00"))
    _prereg_obj, result = compare_with_prereg(path, *accounts, root=tmp_path, require_post_registration_look=True)
    assert result.prereg_digest is not None


def test_compare_with_prereg_refuses_runs_ending_early(tmp_path) -> None:
    from src.evaluation.comparison_prereg import compare_with_prereg

    path = register_comparison(_prereg(test_end=SPLIT + pd.Timedelta(days=900)), root=tmp_path)
    with pytest.raises(DataIntegrityError, match="end before the preregistered test_end"):
        compare_with_prereg(path, _account("flow_mom_top20", BASE_DIGEST, 0.5),
                            _account("flow_mom_top20", CAND_DIGEST), root=tmp_path)


def test_test_end_must_follow_split() -> None:
    with pytest.raises(DataIntegrityError, match="test_end must be after split"):
        _prereg(test_end=SPLIT)


def test_overlapping_look_without_recorded_at_is_unprovable_for_acceptance(tmp_path) -> None:
    from src.evaluation.comparison_prereg import compare_with_prereg

    path = register_comparison(_prereg(), root=tmp_path)
    journal = _journal(tmp_path)
    journal.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "strategy_id": "flow_mom_top20", "spec_digest": "s" * 64, "signal_digest": BASE_DIGEST, "definition_digest": BASE_DIGEST,
        "window_start": "2026-01-01T00:00:00+00:00", "window_end": "2026-04-01T00:00:00+00:00",
        "purpose": "evaluation",
    }
    with journal.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    with pytest.raises(DataIntegrityError, match="freshness unprovable"):
        compare_with_prereg(path, _account("flow_mom_top20", BASE_DIGEST, 0.5), _account("flow_mom_top20", CAND_DIGEST),
                            root=tmp_path, require_post_registration_look=True)


def test_retrain_inside_window_still_matches(tmp_path) -> None:
    from dataclasses import replace

    from src.evaluation.comparison_prereg import compare_with_prereg

    path = register_comparison(_prereg(), root=tmp_path)
    baseline = replace(_account("flow_mom_top20", "e" * 64, 0.5), definition_digest=BASE_DIGEST)
    candidate = replace(_account("flow_mom_top20", "f" * 64), definition_digest=CAND_DIGEST)
    _prereg_obj, result = compare_with_prereg(path, baseline, candidate, root=tmp_path)
    assert result.prereg_digest is not None


def test_legacy_run_without_definition_refused(tmp_path) -> None:
    from dataclasses import replace

    from src.evaluation.comparison_prereg import compare_with_prereg

    path = register_comparison(_prereg(), root=tmp_path)
    legacy = replace(_account("flow_mom_top20", CAND_DIGEST), definition_digest=None)
    with pytest.raises(DataIntegrityError, match="predates definition digests"):
        compare_with_prereg(path, _account("flow_mom_top20", BASE_DIGEST, 0.5), legacy, root=tmp_path)


def test_row_without_definition_counts_as_foreign(tmp_path) -> None:
    from src.evaluation.comparison_prereg import compare_with_prereg

    path = register_comparison(_prereg(), root=tmp_path)
    journal = _journal(tmp_path)
    journal.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "strategy_id": "flow_mom_top20", "spec_digest": "s" * 64, "signal_digest": CAND_DIGEST,
        "window_start": "2026-01-01T00:00:00+00:00", "window_end": "2026-04-01T00:00:00+00:00",
        "purpose": "evaluation", "recorded_at": "2000-01-01T00:00:00+00:00",
    }
    with journal.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    with pytest.raises(DataIntegrityError, match="another signal observed"):
        compare_with_prereg(path, _account("flow_mom_top20", BASE_DIGEST, 0.5), _account("flow_mom_top20", CAND_DIGEST),
                            root=tmp_path, require_post_registration_look=True)


def test_look_budget_caps_registrations(tmp_path) -> None:
    register_comparison(_prereg(name="fam_a"), root=tmp_path)
    register_comparison(_prereg(name="fam_b", test_end=SPLIT + pd.Timedelta(days=180)), root=tmp_path)
    with pytest.raises(DataIntegrityError, match="look budget exceeded"):
        register_comparison(_prereg(name="fam_c"), root=tmp_path)
    assert not comparison_prereg_path("fam_c", root=tmp_path).exists()


def test_look_budget_rechecked_on_compare(tmp_path) -> None:
    from src.evaluation.comparison_prereg import compare_with_prereg

    path = register_comparison(_prereg(name="fam_a"), root=tmp_path)
    register_comparison(_prereg(name="fam_b"), root=tmp_path)
    comparison_prereg_path("fam_c", root=tmp_path).write_text(
        json.dumps(_prereg(name="fam_c").to_payload(), indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    with pytest.raises(DataIntegrityError, match="look budget exceeded"):
        compare_with_prereg(path, _account("flow_mom_top20", BASE_DIGEST, 0.5), _account("flow_mom_top20", CAND_DIGEST),
                            root=tmp_path, require_post_registration_look=True)


def test_alpha_below_floor_refused() -> None:
    from dataclasses import replace

    with pytest.raises(DataIntegrityError, match="more lenient"):
        _prereg(criteria=replace(CRITERIA, alpha=0.025))
    assert _prereg(criteria=replace(CRITERIA, alpha=0.10)).criteria.alpha == 0.10


@pytest.mark.parametrize("prefix", [
    (("2026-09-25T00:00:00+00:00", "short"),),
    (("", "a" * 64),),
    (("b", "a" * 64), ("a", "a" * 64)),
    [("a", "a" * 64)],
])
def test_model_prefix_validated(prefix) -> None:
    with pytest.raises(DataIntegrityError, match="candidate_model_prefix"):
        _prereg(candidate_model_prefix=prefix)


def test_model_prefix_payload_must_be_pairs(tmp_path) -> None:
    path = register_comparison(_prereg(), root=tmp_path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["candidate_model_prefix"] = "x"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(DataIntegrityError, match="list of"):
        load_comparison_prereg(path)


def test_unreadable_sibling_record_fails_closed(tmp_path) -> None:
    path = comparison_prereg_path("fam_a", root=tmp_path)
    register_comparison(_prereg(name="fam_a"), root=tmp_path)
    (path.parent / "broken.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(DataIntegrityError, match="unreadable"):
        register_comparison(_prereg(name="fam_b"), root=tmp_path)
