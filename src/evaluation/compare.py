"""Paired baseline vs candidate verdict on two finished `backtest account` runs."""

from __future__ import annotations

import hashlib
import io
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.errors import DataIntegrityError
from src.core.bootstrap import iter_stationary_bootstrap_index_chunks, stationary_bootstrap_max_blocks
from src.core.params import REPORT_BOOTSTRAP_PATHS, REPORT_BOOTSTRAP_SEED
from src.evaluation.account_runs import (
    account_survival_flags,
    deployed_returns_from_equity,
)
from src.evaluation.standard import CheckResult
from src.quant.evaluation.reliability import derive_block_size

_CRITERIA_FIELDS = (
    "alpha",
    "mdd_margin",
    "min_reference_days",
    "min_test_days",
    "min_year_days",
    "max_losing_years",
)
_INT_FIELDS = frozenset({"min_reference_days", "min_test_days", "min_year_days", "max_losing_years"})
_MIN_INT_BOUND = {"min_reference_days": 1, "min_test_days": 1, "min_year_days": 1, "max_losing_years": 0}
_COMPARABLE_FIELDS = ("capital", "execution", "policy", "evaluation_start", "evaluation_end", "design_data_cutoff")
# Measured replay outcomes stored under ``execution``; they differ between books by construction.
_EXECUTION_OUTCOME_KEYS = frozenset({"maker_fill_fraction"})


class ComparisonVerdict(StrEnum):
    PASS = "pass"  # noqa: S105 - enum member name, not a credential
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"
    INVALID = "invalid"


@dataclass(frozen=True, slots=True)
class ComparisonCriteria:
    alpha: float
    mdd_margin: float
    min_reference_days: int
    min_test_days: int
    min_year_days: int
    max_losing_years: int


@dataclass(frozen=True, slots=True)
class AccountRun:
    run_id: str
    account_sha256: str
    daily_sha256: str
    strategy_id: str
    signal_digest: str
    returns: pd.Series
    capital: float
    execution: Mapping[str, object]
    policy: Mapping[str, object]
    evaluation_start: pd.Timestamp
    evaluation_end: pd.Timestamp
    design_data_cutoff: pd.Timestamp
    liquidated: bool
    definition_digest: str | None


@dataclass(frozen=True, slots=True)
class ComparisonResult:
    verdict: ComparisonVerdict
    criteria_digest: str
    baseline: str
    candidate: str
    split: pd.Timestamp
    test_end: pd.Timestamp
    reference_days: int
    test_days: int
    checks: tuple[CheckResult, ...]
    baseline_account_sha256: str
    candidate_account_sha256: str
    baseline_daily_sha256: str
    candidate_daily_sha256: str
    allowed_policy_diff: tuple[str, ...]
    prereg_digest: str | None = None

    @property
    def digest(self) -> str:
        payload = {
            "verdict": self.verdict.value,
            "criteria_digest": self.criteria_digest,
            "baseline": self.baseline,
            "candidate": self.candidate,
            "split": self.split.isoformat(),
            "test_end": self.test_end.isoformat(),
            "reference_days": self.reference_days,
            "test_days": self.test_days,
            "checks": [asdict(check) for check in self.checks],
            "baseline_account_sha256": self.baseline_account_sha256,
            "candidate_account_sha256": self.candidate_account_sha256,
            "baseline_daily_sha256": self.baseline_daily_sha256,
            "candidate_daily_sha256": self.candidate_daily_sha256,
            "allowed_policy_diff": list(self.allowed_policy_diff),
            "prereg_digest": self.prereg_digest,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def comparison_criteria_digest(criteria: ComparisonCriteria) -> str:
    raw = json.dumps(asdict(criteria), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_comparison_criteria(path: Path) -> ComparisonCriteria:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DataIntegrityError(f"comparison criteria unreadable: {path}: {exc}") from exc
    return comparison_criteria_from_mapping(raw)


def comparison_criteria_from_mapping(raw: object) -> ComparisonCriteria:
    if not isinstance(raw, dict) or set(raw) != set(_CRITERIA_FIELDS):
        missing = sorted(set(_CRITERIA_FIELDS) - set(raw)) if isinstance(raw, dict) else list(_CRITERIA_FIELDS)
        extra = sorted(set(raw) - set(_CRITERIA_FIELDS)) if isinstance(raw, dict) else []
        raise DataIntegrityError(f"comparison criteria keys mismatch: missing={missing} extra={extra}")
    values: dict[str, Any] = {}
    for key in _CRITERIA_FIELDS:
        value = raw[key]
        if isinstance(value, bool):
            raise DataIntegrityError(f"comparison criteria {key} must not be a bool")
        if key in _INT_FIELDS:
            if not isinstance(value, int):
                raise DataIntegrityError(f"comparison criteria {key} must be an int")
            if value < _MIN_INT_BOUND[key]:
                raise DataIntegrityError(f"comparison criteria {key} out of range")
            values[key] = value
            continue
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise DataIntegrityError(f"comparison criteria {key} must be a finite number")
        values[key] = float(value)
    if not 0.0 < values["alpha"] < 0.5:
        raise DataIntegrityError("comparison criteria alpha out of range")
    if values["mdd_margin"] < 0.0:
        raise DataIntegrityError("comparison criteria mdd_margin out of range")
    return ComparisonCriteria(**values)


def load_account_run(run_dir: Path) -> AccountRun:
    root = Path(run_dir)
    try:
        payload = json.loads((root / "account.json").read_text(encoding="utf-8"))
        daily_bytes = (root / "account_daily.parquet").read_bytes()
        frame = pd.read_parquet(io.BytesIO(daily_bytes))
        capital = float(payload["capital"])
        returns = deployed_returns_from_equity(frame, capital, "account_returns")
        if not (returns.index.is_unique and returns.index.is_monotonic_increasing):
            raise DataIntegrityError("account daily index must be unique and increasing")
        base_liq, stress_liq, breaches = account_survival_flags(payload)
        execution = payload["execution"]
        policy = payload["policy"]
        if not isinstance(execution, Mapping) or not isinstance(policy, Mapping):
            raise DataIntegrityError("execution and policy must be mappings")
        account_sha256 = hashlib.sha256((root / "account.json").read_bytes()).hexdigest()
        daily_sha256 = hashlib.sha256(daily_bytes).hexdigest()
        signal_digest = payload["signal_digest"]
        if not isinstance(signal_digest, str) or not signal_digest:
            raise DataIntegrityError("account signal_digest must be a non-empty string")
        strategy_id = payload["strategy_id"]
        if not isinstance(strategy_id, str) or not strategy_id:
            raise DataIntegrityError("account strategy_id must be a non-empty string")
        definition_digest = payload.get("definition_digest")
        if definition_digest is not None and (not isinstance(definition_digest, str) or not definition_digest):
            raise DataIntegrityError("account definition_digest must be a non-empty string when present")
        return AccountRun(
            run_id=root.name,
            account_sha256=account_sha256,
            daily_sha256=daily_sha256,
            strategy_id=strategy_id,
            signal_digest=signal_digest,
            returns=returns,
            capital=capital,
            execution=dict(execution),
            policy=dict(policy),
            evaluation_start=_utc_timestamp(payload["evaluation_start"]),
            evaluation_end=_utc_timestamp(payload["evaluation_end"]),
            design_data_cutoff=_utc_timestamp(payload["design_data_cutoff"]),
            liquidated=bool(base_liq or stress_liq or breaches > 0),
            definition_digest=definition_digest,
        )
    except (DataIntegrityError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise DataIntegrityError(f"account run unreadable: {run_dir}: {exc}") from exc


def compare_runs(
    baseline: AccountRun,
    candidate: AccountRun,
    criteria: ComparisonCriteria,
    *,
    split: pd.Timestamp | None = None,
    test_end: pd.Timestamp | None = None,
    allowed_policy_diff: frozenset[str] = frozenset(),
) -> ComparisonResult:
    split_ts = _utc_timestamp(split if split is not None else candidate.design_data_cutoff)
    end_ts = _utc_timestamp(test_end if test_end is not None else candidate.evaluation_end)
    criteria_digest = comparison_criteria_digest(criteria)
    allowed = tuple(sorted(allowed_policy_diff))
    differing = _differing_fields(baseline, candidate, allowed_policy_diff)
    if differing:
        invalid_checks = (
            CheckResult("I1_COMPARABLE", "integrity", False, None, "identical inputs", "differs: " + ", ".join(differing)),
            *_not_evaluated(),
        )
        return _result(ComparisonVerdict.INVALID, criteria_digest, baseline, candidate, split_ts, end_ts, 0, 0, invalid_checks, allowed)

    if not baseline.evaluation_start < split_ts < end_ts:
        raise DataIntegrityError("comparison split must lie strictly inside (evaluation_start, test_end)")
    index = candidate.returns.index
    reference_mask = np.asarray(index < split_ts)
    test_mask = np.asarray((index >= split_ts) & (index < end_ts))
    reference_days = int(reference_mask.sum())
    test_days = int(test_mask.sum())
    years = test_days / 365.0

    log_cand = _log_growth(candidate.returns.to_numpy(dtype="float64"))
    log_base = _log_growth(baseline.returns.to_numpy(dtype="float64"))
    diff = np.where(np.isfinite(log_cand - log_base), log_cand - log_base, -np.inf)

    checks: list[CheckResult] = [CheckResult("I1_COMPARABLE", "integrity", True, None, "identical inputs", "comparable")]
    enough = reference_days >= criteria.min_reference_days and test_days >= criteria.min_test_days
    if enough:
        indices = _shared_bootstrap_indices(
            candidate.returns.to_numpy(dtype="float64")[reference_mask], test_days
        )
        growth_ref_cand = log_cand[reference_mask][indices].sum(axis=1) / years
        growth_test_cand = log_cand[test_mask].sum() / years
        checks.append(_threshold_check(
            "A1_ABSOLUTE_GROWTH", "edge", growth_test_cand,
            np.quantile(growth_ref_cand, criteria.alpha, method="inverted_cdf"),
        ))
        diff_ref = diff[reference_mask][indices].sum(axis=1) / years
        checks.append(_threshold_check(
            "B1_NONINFERIORITY", "edge", diff[test_mask].sum() / years,
            np.quantile(diff_ref, criteria.alpha, method="inverted_cdf"),
        ))
    else:
        checks.extend(_not_evaluated_codes(("A1_ABSOLUTE_GROWTH", "edge"), ("B1_NONINFERIORITY", "edge")))

    mdd_candidate = _max_drawdown(candidate.returns.to_numpy(dtype="float64")[test_mask])
    mdd_baseline = _max_drawdown(baseline.returns.to_numpy(dtype="float64")[test_mask])
    mdd_threshold = mdd_baseline + criteria.mdd_margin
    checks.append(CheckResult(
        "C1_DRAWDOWN", "risk", bool(mdd_candidate <= mdd_threshold), float(mdd_candidate),
        f"<= {mdd_threshold:.6g}", "candidate drawdown within baseline plus margin",
    ))

    checks.append(_yearly_check(diff[np.asarray(index < end_ts)], index[np.asarray(index < end_ts)], criteria))
    checks.append(CheckResult(
        "S1_SURVIVAL", "survival", not candidate.liquidated, float(candidate.liquidated),
        "liquidated == False", "candidate not liquidated",
    ))

    if any(check.passed is False for check in checks):
        verdict = ComparisonVerdict.FAIL
    elif not enough or any(check.passed is None for check in checks):
        verdict = ComparisonVerdict.INCONCLUSIVE
    else:
        verdict = ComparisonVerdict.PASS
    return _result(verdict, criteria_digest, baseline, candidate, split_ts, end_ts, reference_days, test_days, tuple(checks), allowed)


def _result(
    verdict: ComparisonVerdict,
    criteria_digest: str,
    baseline: AccountRun,
    candidate: AccountRun,
    split: pd.Timestamp,
    test_end: pd.Timestamp,
    reference_days: int,
    test_days: int,
    checks: tuple[CheckResult, ...],
    allowed_policy_diff: tuple[str, ...],
) -> ComparisonResult:
    return ComparisonResult(
        verdict=verdict,
        criteria_digest=criteria_digest,
        baseline=baseline.run_id,
        candidate=candidate.run_id,
        split=split,
        test_end=test_end,
        reference_days=reference_days,
        test_days=test_days,
        checks=checks,
        baseline_account_sha256=baseline.account_sha256,
        candidate_account_sha256=candidate.account_sha256,
        baseline_daily_sha256=baseline.daily_sha256,
        candidate_daily_sha256=candidate.daily_sha256,
        allowed_policy_diff=allowed_policy_diff,
    )


def _utc_timestamp(value: object) -> pd.Timestamp:
    ts = pd.Timestamp(str(value))
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _differing_fields(baseline: AccountRun, candidate: AccountRun, allowed_policy_diff: frozenset[str]) -> list[str]:
    differing = [
        name for name in _COMPARABLE_FIELDS
        if _comparable_value(baseline, name, allowed_policy_diff) != _comparable_value(candidate, name, allowed_policy_diff)
    ]
    if not baseline.returns.index.equals(candidate.returns.index):
        differing.append("index")
    return differing


def _comparable_value(run: AccountRun, name: str, allowed_policy_diff: frozenset[str]) -> object:
    if name == "execution":
        return {key: item for key, item in run.execution.items() if key not in _EXECUTION_OUTCOME_KEYS}
    if name == "policy":
        return {key: item for key, item in run.policy.items() if key not in allowed_policy_diff}
    return getattr(run, name)


def _log_growth(returns: np.ndarray) -> np.ndarray:
    growth = np.full(returns.shape, -np.inf, dtype="float64")
    alive = returns > -1.0
    growth[alive] = np.log1p(returns[alive])
    return growth


def _max_drawdown(returns: np.ndarray) -> float:
    equity = np.concatenate(([1.0], np.cumprod(1.0 + np.maximum(returns, -1.0))))
    running_max = np.maximum.accumulate(equity)
    return float(np.max(1.0 - equity / running_max))


def _shared_bootstrap_indices(reference: np.ndarray, path_len: int) -> np.ndarray:
    mean_block = max(1, int(derive_block_size(reference)))
    max_blocks = max(path_len, stationary_bootstrap_max_blocks(path_len, mean_block))
    rng = np.random.default_rng(int(REPORT_BOOTSTRAP_SEED))
    out = np.empty((int(REPORT_BOOTSTRAP_PATHS), int(path_len)), dtype="int64")
    filled = 0
    for chunk in iter_stationary_bootstrap_index_chunks(
        rng,
        source_len=int(reference.size),
        path_len=int(path_len),
        n_replicates=int(REPORT_BOOTSTRAP_PATHS),
        mean_block=mean_block,
        chunk_size=min(int(REPORT_BOOTSTRAP_PATHS), 500),
        max_blocks=max_blocks,
    ):
        rows = chunk.indices.shape[0]
        out[filled : filled + rows] = chunk.indices
        filled += rows
    return out


def _threshold_check(code: str, group: str, value: float, threshold: float) -> CheckResult:
    return CheckResult(code, group, bool(math.isfinite(value) and value >= threshold), float(value), f">= {threshold:.6g}", "paired bootstrap lower quantile")


def _yearly_check(diff: np.ndarray, index: pd.DatetimeIndex, criteria: ComparisonCriteria) -> CheckResult:
    frame = pd.Series(diff, index=index)
    counts = frame.groupby(index.year).size()
    sums = frame.groupby(index.year).sum()
    qualifying = counts[counts >= criteria.min_year_days].index
    if len(qualifying) == 0:
        return CheckResult("Y1_YEARLY_PAIRED", "robustness", None, None, f"<= {criteria.max_losing_years}", "no qualifying calendar year")
    losing = int((sums.loc[qualifying] < 0).sum())
    return CheckResult(
        "Y1_YEARLY_PAIRED", "robustness", losing <= criteria.max_losing_years, float(losing),
        f"<= {criteria.max_losing_years}", "losing calendar years of paired log growth",
    )


def _not_evaluated() -> tuple[CheckResult, ...]:
    return tuple(
        CheckResult(code, group, None, None, "not evaluated", "comparison invalid")
        for code, group in (
            ("A1_ABSOLUTE_GROWTH", "edge"),
            ("B1_NONINFERIORITY", "edge"),
            ("C1_DRAWDOWN", "risk"),
            ("Y1_YEARLY_PAIRED", "robustness"),
            ("S1_SURVIVAL", "survival"),
        )
    )


def _not_evaluated_codes(*codes: tuple[str, str]) -> list[CheckResult]:
    return [CheckResult(code, group, None, None, "not evaluated", "insufficient reference or test days") for code, group in codes]
