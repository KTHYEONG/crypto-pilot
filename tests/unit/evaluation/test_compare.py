"""Paired baseline vs candidate comparator on synthetic finished account runs."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.evaluation.compare as compare_mod
from src.common.errors import DataIntegrityError
from src.evaluation.compare import (
    ComparisonCriteria,
    ComparisonVerdict,
    compare_runs,
    comparison_criteria_digest,
    load_account_run,
    load_comparison_criteria,
)

START = pd.Timestamp("2024-01-01", tz="UTC")
N_DAYS = 900
INDEX = pd.date_range(START, periods=N_DAYS, freq="D", tz="UTC")
CUTOFF = pd.Timestamp("2026-01-01", tz="UTC")
SIGNAL_DIGEST = "a" * 64
CRITERIA = ComparisonCriteria(
    alpha=0.05,
    mdd_margin=0.05,
    min_reference_days=30,
    min_test_days=30,
    min_year_days=30,
    max_losing_years=0,
)


@pytest.fixture(autouse=True)
def _bootstrap_budget(monkeypatch):
    monkeypatch.setattr(compare_mod, "REPORT_BOOTSTRAP_PATHS", 200)


def _returns(n: int = N_DAYS, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 0.001 + 0.01 * rng.standard_normal(n)


def _write(run_dir: Path, returns: np.ndarray, *, index=INDEX, cutoff=CUTOFF,
           maker_fee_bps: float = 2.0, liquidated: str | None = None) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    equity = 1000.0 * np.cumprod(1.0 + np.asarray(returns, dtype="float64"))
    pd.DataFrame({"equity": equity, "exposure": np.ones(len(index))}, index=index).to_parquet(
        run_dir / "account_daily.parquet"
    )
    payload = {
        "capital": 1000.0,
        "strategy_id": "flow_mom_top20",
        "signal_digest": SIGNAL_DIGEST,
        "execution": {"mode": "maker", "maker_fee_bps": maker_fee_bps, "taker_fee_bps": 5.0},
        "policy": {"kind": "growth", "exposure_max": 1.5},
        "evaluation_start": START.isoformat(),
        "evaluation_end": (START + pd.Timedelta(days=N_DAYS)).isoformat(),
        "design_data_cutoff": cutoff.isoformat(),
        "liquidated_at": liquidated,
        "initial_margin_breaches": 0,
        "stress_execution": {"liquidated_at": None},
    }
    (run_dir / "account.json").write_text(json.dumps(payload), encoding="utf-8")


def _pair(tmp_path: Path, base: np.ndarray, cand: np.ndarray, *, cutoff=CUTOFF,
          cand_index=INDEX, maker_fee_bps: float = 2.0, cand_liquidated: str | None = None):
    _write(tmp_path / "baseline", base, cutoff=cutoff)
    _write(tmp_path / "candidate", cand, index=cand_index, cutoff=cutoff,
           maker_fee_bps=maker_fee_bps, liquidated=cand_liquidated)
    return load_account_run(tmp_path / "baseline"), load_account_run(tmp_path / "candidate")


def _check(result, code: str):
    return next(check for check in result.checks if check.code == code)


def test_identical_runs_pass_noninferiority(tmp_path) -> None:
    base = _returns()
    baseline, candidate = _pair(tmp_path, base, base)
    result = compare_runs(baseline, candidate, CRITERIA)
    b1 = _check(result, "B1_NONINFERIORITY")
    assert b1.value == pytest.approx(0.0, abs=1e-12)
    assert b1.passed is True
    assert result.verdict == ComparisonVerdict.PASS


def test_worse_candidate_fails_b1(tmp_path) -> None:
    base = _returns()
    cand = base.copy()
    cand[N_DAYS - 169 :] -= 0.001
    baseline, candidate = _pair(tmp_path, base, cand)
    result = compare_runs(baseline, candidate, CRITERIA)
    assert _check(result, "B1_NONINFERIORITY").passed is False
    assert result.verdict == ComparisonVerdict.FAIL


def test_mismatched_execution_invalid(tmp_path) -> None:
    base = _returns()
    baseline, candidate = _pair(tmp_path, base, base, maker_fee_bps=3.0)
    result = compare_runs(baseline, candidate, CRITERIA)
    assert result.verdict == ComparisonVerdict.INVALID
    i1 = _check(result, "I1_COMPARABLE")
    assert i1.passed is False
    assert "execution" in i1.reason
    assert _check(result, "B1_NONINFERIORITY").passed is None


def test_measured_fill_fraction_does_not_break_comparability(tmp_path) -> None:
    base = _returns()
    baseline, candidate = _pair(tmp_path, base, base)
    for run_dir, fraction in ((tmp_path / "baseline", 0.9635), (tmp_path / "candidate", 0.9647)):
        payload = json.loads((run_dir / "account.json").read_text(encoding="utf-8"))
        payload["execution"]["maker_fill_fraction"] = fraction
        (run_dir / "account.json").write_text(json.dumps(payload), encoding="utf-8")
    baseline, candidate = load_account_run(tmp_path / "baseline"), load_account_run(tmp_path / "candidate")
    result = compare_runs(baseline, candidate, CRITERIA)
    assert _check(result, "I1_COMPARABLE").passed is True
    assert result.verdict == ComparisonVerdict.PASS


def test_mismatched_index_invalid(tmp_path) -> None:
    base = _returns()
    cand_index = INDEX.delete(100)
    baseline, candidate = _pair(tmp_path, base, np.delete(base, 100), cand_index=cand_index)
    result = compare_runs(baseline, candidate, CRITERIA)
    assert result.verdict == ComparisonVerdict.INVALID
    assert "index" in _check(result, "I1_COMPARABLE").reason


def test_short_test_inconclusive(tmp_path) -> None:
    base = _returns()
    short_cutoff = START + pd.Timedelta(days=N_DAYS - 10)
    baseline, candidate = _pair(tmp_path, base, base, cutoff=short_cutoff)
    result = compare_runs(baseline, candidate, CRITERIA)
    assert result.test_days == 10
    assert result.verdict == ComparisonVerdict.INCONCLUSIVE
    assert _check(result, "A1_ABSOLUTE_GROWTH").passed is None
    assert _check(result, "B1_NONINFERIORITY").passed is None


def test_drawdown_margin(tmp_path) -> None:
    base = _returns()
    base[N_DAYS - 169 :] = 0.0
    cand = base.copy()
    cand[N_DAYS - 169] = -(CRITERIA.mdd_margin + 0.01)
    baseline, candidate = _pair(tmp_path, base, cand)
    result = compare_runs(baseline, candidate, CRITERIA)
    assert _check(result, "C1_DRAWDOWN").passed is False


@pytest.mark.parametrize("max_losing", [0, 1])
def test_yearly_losing_count(tmp_path, max_losing: int) -> None:
    base = _returns()
    cand = base.copy()
    years = INDEX.year.to_numpy()
    cand[years == 2025] -= 0.001
    baseline, candidate = _pair(tmp_path, base, cand)
    criteria = replace(CRITERIA, max_losing_years=max_losing)
    y1 = _check(compare_runs(baseline, candidate, criteria), "Y1_YEARLY_PAIRED")
    assert y1.value == 1.0
    assert y1.passed is (max_losing >= 1)


def test_liquidated_candidate_fails_s1(tmp_path) -> None:
    base = _returns()
    baseline, candidate = _pair(tmp_path, base, base, cand_liquidated="2026-03-01T00:00:00+00:00")
    result = compare_runs(baseline, candidate, CRITERIA)
    assert _check(result, "S1_SURVIVAL").passed is False
    assert result.verdict == ComparisonVerdict.FAIL


def test_liquidation_fails_even_when_data_is_short(tmp_path) -> None:
    base = _returns()
    short_cutoff = START + pd.Timedelta(days=N_DAYS - 10)
    _write(tmp_path / "baseline", base, cutoff=short_cutoff)
    _write(tmp_path / "candidate", base, cutoff=short_cutoff, liquidated="2026-03-01T00:00:00+00:00")
    result = compare_runs(load_account_run(tmp_path / "baseline"), load_account_run(tmp_path / "candidate"), CRITERIA)
    assert _check(result, "A1_ABSOLUTE_GROWTH").passed is None
    assert result.verdict == ComparisonVerdict.FAIL


def test_unordered_daily_index_fails_closed(tmp_path) -> None:
    base = _returns()
    _write(tmp_path / "baseline", base, index=INDEX[::-1])
    with pytest.raises(DataIntegrityError, match="unique and increasing"):
        load_account_run(tmp_path / "baseline")


def test_future_perturbation_invariance(tmp_path) -> None:
    split = START + pd.Timedelta(days=500)
    test_end = START + pd.Timedelta(days=700)

    def _run(seed: int):
        base = _returns(seed=0)
        cand = _returns(seed=1)
        rng = np.random.default_rng(seed)
        base[700:] = rng.standard_normal(N_DAYS - 700) * 0.05
        cand[700:] = rng.standard_normal(N_DAYS - 700) * 0.05
        baseline, candidate = _pair(tmp_path / f"run{seed}", base, cand)
        return compare_runs(baseline, candidate, CRITERIA, split=split, test_end=test_end)

    first, second = _run(2), _run(3)
    for code in ("A1_ABSOLUTE_GROWTH", "B1_NONINFERIORITY", "C1_DRAWDOWN", "Y1_YEARLY_PAIRED"):
        assert _check(first, code).value == pytest.approx(_check(second, code).value)


def test_deterministic_digest(tmp_path) -> None:
    base = _returns()
    cand = base.copy()
    cand[-100:] -= 0.0005
    baseline, candidate = _pair(tmp_path, base, cand)
    first = compare_runs(baseline, candidate, CRITERIA)
    second = compare_runs(baseline, candidate, CRITERIA)
    assert first.digest == second.digest
    assert first.checks == second.checks
    assert comparison_criteria_digest(CRITERIA) == comparison_criteria_digest(CRITERIA)


@pytest.mark.parametrize(
    ("mutate", "key"),
    [
        (lambda d: d.update(extra=1), "extra"),
        (lambda d: d.pop("alpha"), "alpha"),
        (lambda d: d.update(alpha=True), "alpha"),
        (lambda d: d.update(alpha=0.6), "alpha"),
    ],
)
def test_criteria_strict_keys(tmp_path, mutate, key: str) -> None:
    payload = {
        "alpha": 0.05, "mdd_margin": 0.05, "min_reference_days": 30,
        "min_test_days": 30, "min_year_days": 30, "max_losing_years": 0,
    }
    mutate(payload)
    path = tmp_path / "criteria.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(DataIntegrityError, match=key):
        load_comparison_criteria(path)


def test_criteria_unreadable_file_fails_closed(tmp_path) -> None:
    with pytest.raises(DataIntegrityError, match="unreadable"):
        load_comparison_criteria(tmp_path / "missing.json")


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ('{"alpha": 0.05, "mdd_margin": 0.05, "min_reference_days": 30.5, "min_test_days": 30, "min_year_days": 30, "max_losing_years": 0}', "min_reference_days must be an int"),
        ('{"alpha": 0.05, "mdd_margin": 0.05, "min_reference_days": 30, "min_test_days": 0, "min_year_days": 30, "max_losing_years": 0}', "min_test_days out of range"),
        ('{"alpha": 0.05, "mdd_margin": NaN, "min_reference_days": 30, "min_test_days": 30, "min_year_days": 30, "max_losing_years": 0}', "mdd_margin must be a finite number"),
        ('{"alpha": 0.05, "mdd_margin": -0.1, "min_reference_days": 30, "min_test_days": 30, "min_year_days": 30, "max_losing_years": 0}', "mdd_margin out of range"),
    ],
)
def test_criteria_range_and_type_guards(tmp_path, raw: str, match: str) -> None:
    path = tmp_path / "criteria.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(DataIntegrityError, match=match):
        load_comparison_criteria(path)


def test_missing_account_run_fails_closed(tmp_path) -> None:
    with pytest.raises(DataIntegrityError, match="account run unreadable"):
        load_account_run(tmp_path / "absent")


def test_non_mapping_execution_fails_closed(tmp_path) -> None:
    base = _returns()
    _write(tmp_path / "baseline", base)
    payload = json.loads((tmp_path / "baseline" / "account.json").read_text(encoding="utf-8"))
    payload["execution"] = "maker"
    (tmp_path / "baseline" / "account.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(DataIntegrityError, match="execution and policy must be mappings"):
        load_account_run(tmp_path / "baseline")


def test_empty_definition_digest_fails_closed(tmp_path) -> None:
    _write(tmp_path / "baseline", _returns())
    payload = json.loads((tmp_path / "baseline" / "account.json").read_text(encoding="utf-8"))
    payload["definition_digest"] = ""
    (tmp_path / "baseline" / "account.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(DataIntegrityError, match="definition_digest must be a non-empty string"):
        load_account_run(tmp_path / "baseline")


def test_split_outside_evaluation_window_rejected(tmp_path) -> None:
    base = _returns()
    baseline, candidate = _pair(tmp_path, base, base)
    with pytest.raises(DataIntegrityError, match="strictly inside"):
        compare_runs(baseline, candidate, CRITERIA, split=baseline.evaluation_start)


def test_no_qualifying_year_is_inconclusive(tmp_path) -> None:
    base = _returns()
    baseline, candidate = _pair(tmp_path, base, base)
    criteria = replace(CRITERIA, min_year_days=10_000)
    result = compare_runs(baseline, candidate, criteria)
    assert _check(result, "Y1_YEARLY_PAIRED").passed is None
    assert result.verdict == ComparisonVerdict.INCONCLUSIVE


def _pair_with_policy(tmp_path: Path, baseline_policy: dict, candidate_policy: dict):
    base = _returns()
    _write(tmp_path / "baseline", base)
    _write(tmp_path / "candidate", base)
    _set_policy(tmp_path / "baseline", baseline_policy)
    _set_policy(tmp_path / "candidate", candidate_policy)
    return load_account_run(tmp_path / "baseline"), load_account_run(tmp_path / "candidate")


def _set_policy(run_dir: Path, policy: dict) -> None:
    path = run_dir / "account.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["policy"] = policy
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_policy_diff_invalid_by_default(tmp_path) -> None:
    baseline, candidate = _pair_with_policy(
        tmp_path, {"kind": "growth", "mean_haircut": 0.5}, {"kind": "growth", "mean_haircut": 0.25},
    )
    result = compare_runs(baseline, candidate, CRITERIA)
    assert result.verdict == ComparisonVerdict.INVALID
    assert _check(result, "I1_COMPARABLE").reason == "differs: policy"


def test_declared_policy_diff_comparable(tmp_path) -> None:
    baseline, candidate = _pair_with_policy(
        tmp_path, {"kind": "growth", "mean_haircut": 0.5}, {"kind": "growth", "mean_haircut": 0.25},
    )
    result = compare_runs(baseline, candidate, CRITERIA, allowed_policy_diff=frozenset({"mean_haircut"}))
    assert _check(result, "I1_COMPARABLE").passed is True
    assert result.verdict != ComparisonVerdict.INVALID
    assert result.allowed_policy_diff == ("mean_haircut",)


def test_empty_signal_digest_fails_closed(tmp_path) -> None:
    base = _returns()
    _write(tmp_path / "baseline", base)
    path = tmp_path / "baseline" / "account.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["signal_digest"] = ""
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(DataIntegrityError, match="signal_digest"):
        load_account_run(tmp_path / "baseline")


def test_empty_strategy_id_fails_closed(tmp_path) -> None:
    base = _returns()
    _write(tmp_path / "baseline", base)
    path = tmp_path / "baseline" / "account.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["strategy_id"] = ""
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(DataIntegrityError, match="strategy_id"):
        load_account_run(tmp_path / "baseline")


def test_undeclared_second_policy_diff_still_invalid(tmp_path) -> None:
    baseline, candidate = _pair_with_policy(
        tmp_path,
        {"kind": "growth", "mean_haircut": 0.5, "exposure_max": 1.5},
        {"kind": "growth", "mean_haircut": 0.25, "exposure_max": 1.0},
    )
    result = compare_runs(baseline, candidate, CRITERIA, allowed_policy_diff=frozenset({"mean_haircut"}))
    assert result.verdict == ComparisonVerdict.INVALID
    assert _check(result, "I1_COMPARABLE").reason == "differs: policy"
