"""Local strategy evaluation standard: judge the book that trades."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.errors import DataIntegrityError
from src.common.paths import BACKTESTS_DIR
from src.evaluation.account_runs import (
    account_survival_flags as _survival_flags,
)
from src.evaluation.account_runs import (
    deployed_returns_from_equity as _deployed_from_equity,
)
from src.evaluation.account_runs import (
    utc_series as _utc_series,
)
from src.strategy.features import FEATURE_REGISTRY
from src.strategy.targets import (
    FLOW_MOM_TOP20,
    FLOW_MOM_TOP20_GROWTH,
    FLOW_MOM_TOP40_CONTROL,
    resolve_strategy_id,
)

logger = logging.getLogger("EvaluateCli")

_EXIT_BY_VERDICT = {"accept": 0, "inconclusive": 2, "reject": 3, "invalid": 4}
_EXIT_BY_COMPARISON = {"pass": 0, "inconclusive": 2, "fail": 3, "invalid": 4}


def add_evaluate_commands(evaluate_parser: argparse.ArgumentParser) -> None:
    """Register the local evaluation standard leaves (never reads paper/live ledgers)."""
    sub = evaluate_parser.add_subparsers(dest="command", required=True)
    strategy = sub.add_parser(
        "strategy",
        help="Judge a locally researched strategy on historical data only.",
        description="Judge the same book that trades: unit book for edge, deployed sizing book for risk.",
    )
    strategy.add_argument("--strategy", required=True, help="Canonical release strategy id.")
    strategy.add_argument("--unit-run", required=True, help="Finished `backtest strategy` run directory.")
    strategy.add_argument("--stress-from-unit", action="store_true", default=False)
    strategy.add_argument("--account-run", required=True, help="Finished `backtest account` run directory.")
    strategy.add_argument("--neighbors", nargs="*", default=[], help="Finished neighbor `backtest strategy` run directories.")
    strategy.add_argument("--holdout-run", default=None, help="Finished holdout `backtest strategy` run directory (one look).")
    strategy.add_argument("--holdout-account-run", default=None, help="Finished continuous `backtest account` run from discovery start to holdout end (informational leveraged reporting).")
    strategy.add_argument("--accept", action="store_true", default=False)
    strategy.set_defaults(handler=run_evaluate_strategy_command)
    accept = sub.add_parser(
        "ml-tilt-accept",
        help="Record the ML tilt acceptance block for mainnet (dry-run unless --write).",
        description="Bind a C1 ML tilt account replay and its preregistered verdict to the accepted release.",
    )
    accept.add_argument("--account-run", required=True, help="Finished C1 `backtest account` run directory.")
    accept.add_argument("--models", required=True, help="ML tilt model directory the account run replayed.")
    accept.add_argument("--bootstrap", required=True, help="Plain (non-sealed) unit bootstrap parquet path.")
    accept.add_argument("--execution-policy", required=True, help="Daemon execution policy, compared verbatim by the release gate.")
    accept.add_argument("--baseline-run", default=None, help="Finished baseline `backtest account` run (required with --comparison-prereg).")
    accept.add_argument("--comparison-prereg", default=None, help="Registered comparison JSON from `compare-register` (must PASS).")
    accept.add_argument("--write", action="store_true", default=False, help="Write the block into the active store working tree.")
    accept.set_defaults(handler=run_ml_tilt_accept_command)
    compare = sub.add_parser(
        "compare",
        help="Paired baseline vs candidate verdict on two finished `backtest account` runs (same engine, cost and sizing).",
        description="Paired baseline vs candidate verdict on two finished `backtest account` runs (same engine, cost and sizing).",
    )
    compare.add_argument("--baseline-run", required=True, help="Finished baseline `backtest account` run directory.")
    compare.add_argument("--candidate-run", required=True, help="Finished candidate `backtest account` run directory.")
    source = compare.add_mutually_exclusive_group(required=True)
    source.add_argument("--criteria", default=None, help="Comparison criteria JSON path (unregistered).")
    source.add_argument("--prereg", default=None, help="Registered comparison JSON path from `compare-register`.")
    compare.add_argument("--split", default=None, help="Optional UTC reference/test split timestamp (not with --prereg).")
    compare.add_argument("--test-end", default=None, help="Optional UTC exclusive test end timestamp.")
    compare.add_argument("--allow-policy-diff", nargs="*", default=[], help="Policy keys allowed to differ (not with --prereg).")
    compare.set_defaults(handler=run_evaluate_compare_command)
    register = sub.add_parser(
        "compare-register",
        help="Preregister a baseline vs candidate comparison before the candidate observes its test window.",
        description="Freeze criteria, definition digests and declared policy differences; freshness is proven by the holdout journal.",
    )
    register.add_argument("--name", required=True, help="Comparison name ([a-z0-9_-]+).")
    register.add_argument("--strategy", default="flow_mom_top20", help="Holdout journal family key.")
    register.add_argument("--criteria", required=True, help="Comparison criteria JSON path.")
    register.add_argument("--baseline-digest", required=True, help="Baseline definition digest (hex64, see definition-digest).")
    register.add_argument("--candidate-digest", required=True, help="Candidate definition digest (hex64, see definition-digest).")
    register.add_argument(
        "--candidate-ml-tilt-models", type=Path, default=None,
        help="Candidate ML model dir: its current models become a prefix every accepted model set must keep.",
    )
    register.add_argument("--split", required=True, help="UTC reference/test split timestamp.")
    register.add_argument("--test-end", required=True, help="UTC exclusive end of the preregistered test window.")
    register.add_argument("--allow-policy-diff", nargs="*", default=[],
                          help="Candidate policy values allowed to differ from the baseline, as key=<json value>.")
    register.add_argument("--baseline-policy", nargs="*", default=[],
                          help="Baseline values for the same keys, as key=<json value>.")
    register.set_defaults(handler=run_evaluate_compare_register_command)
    definition = sub.add_parser(
        "definition-digest",
        help="Print the model-free definition digest of the Top-20 account book.",
        description="Identity fixed by a preregistration: stable across boundary retrains, bound to the risk overlay.",
    )
    definition.add_argument("--ml-tilt", action="store_true", default=False, help="Bind the ML tilt definition.")
    definition.add_argument("--vol-aware-clip-ref", type=float, default=None, help="Annual sigma reference of the vol-aware clip overlay.")
    definition.set_defaults(handler=run_definition_digest_command)


def run_definition_digest_command(args: argparse.Namespace) -> None:
    """Print the definition digest of the account book, the identity a comparison preregistration fixes."""
    from src.cli.commands.backtest import _definition_digest, _vol_aware_clip_config  # noqa: PLC0415
    from src.common.errors import DataIntegrityError  # noqa: PLC0415
    from src.strategy.targets import FLOW_MOM_TOP20_ACCOUNT_UNIT  # noqa: PLC0415

    try:
        digest = _definition_digest(
            FLOW_MOM_TOP20_ACCOUNT_UNIT, ml_tilt=bool(args.ml_tilt), clip=_vol_aware_clip_config(args),
        )
    except (DataIntegrityError, ValueError) as exc:
        raise SystemExit(f"definition-digest refused: {exc}") from exc
    print(digest)  # noqa: T201


def _family_of(strategy_id: str) -> str:
    if strategy_id.startswith("flow_mom"):
        return "flow_mom"
    return strategy_id


def _read_unit_run(run_dir: Path) -> tuple[dict[str, Any], pd.Series, pd.Series, pd.Series, dict[str, float]]:
    payload = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    daily = pd.read_parquet(run_dir / "daily.parquet")
    base = _utc_series(pd.Series(daily["base_return"].to_numpy(dtype="float64"), index=daily.index), "base_returns")
    stress = _utc_series(pd.Series(daily["stress_return"].to_numpy(dtype="float64"), index=daily.index), "stress_returns")
    if "fill_adv_participation" in daily.columns:
        participation = _utc_series(
            pd.Series(daily["fill_adv_participation"].to_numpy(dtype="float64"), index=daily.index), "participation"
        )
    else:
        participation = pd.Series(dtype="float64")
    funding_by_symbol: dict[str, float] = {}
    try:
        evaluation = payload.get("report_periods", {}).get("evaluation", {})
        per_symbol = evaluation.get("funding_by_symbol", {}).get("stress", {})
        if isinstance(per_symbol, dict):
            funding_by_symbol = {str(k): float(v) for k, v in per_symbol.items() if v is not None}
    except (AttributeError, TypeError, ValueError):
        funding_by_symbol = {}
    if not funding_by_symbol:
        statistics = payload.get("statistics", {}).get("stress", {})
        raw = statistics.get("funding_by_symbol") if isinstance(statistics, dict) else None
        if isinstance(raw, dict):
            funding_by_symbol = {str(k): float(v) for k, v in raw.items() if isinstance(v, (int, float))}
    return payload, base, stress, participation, funding_by_symbol


def _read_neighbor_stress(run_dir: Path) -> pd.Series:
    daily = pd.read_parquet(Path(run_dir) / "daily.parquet")
    return _utc_series(pd.Series(daily["stress_return"].to_numpy(dtype="float64"), index=daily.index), "neighbor")


def _account_max_leverage(frame: pd.DataFrame) -> float:
    if "exposure" not in frame.columns:
        raise DataIntegrityError("account run lacks exposure series")
    try:
        exposure = frame["exposure"].to_numpy(dtype="float64")
    except (TypeError, ValueError) as exc:
        raise DataIntegrityError("account exposure must be finite and non-negative") from exc
    if not exposure.size or not np.isfinite(exposure).all() or (exposure < 0).any():
        raise DataIntegrityError("account exposure must be finite and non-negative")
    return float(exposure.max())


def _read_account_run(run_dir: Path) -> tuple[pd.Series, pd.Series, float, bool, bool, int]:
    base = Path(run_dir) / "account_daily.parquet"
    stress_path = Path(run_dir) / "account_stress_daily.parquet"
    try:
        frame = pd.read_parquet(base)
        stress_frame = pd.read_parquet(stress_path)
        payload = json.loads((Path(run_dir) / "account.json").read_text(encoding="utf-8"))
        capital = float(payload["capital"])
        base_liq, stress_liq, breaches = _survival_flags(payload)
        deployed = _deployed_from_equity(frame, capital, "deployed_returns")
        stress_deployed = _deployed_from_equity(stress_frame, capital, "deployed_stress_returns")
    except DataIntegrityError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise DataIntegrityError("account run predates survival accounting") from exc
    leverage = _account_max_leverage(frame)
    return deployed, stress_deployed, leverage, base_liq, stress_liq, breaches


def _drawdown_min(equity: pd.Series, capital: float) -> float:
    values = np.concatenate(([capital], equity.to_numpy(dtype="float64")))
    running = np.maximum.accumulate(values)
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.where(running > 0, values / running, 1.0)
    return float((relative - 1.0).min())


def _account_informational(account_run: Path) -> dict[str, float]:
    payload = json.loads((Path(account_run) / "account.json").read_text(encoding="utf-8"))
    frame = pd.read_parquet(Path(account_run) / "account_daily.parquet")
    stress_frame = pd.read_parquet(Path(account_run) / "account_stress_daily.parquet")
    stress_equity = pd.Series(stress_frame["equity"].to_numpy(dtype="float64"), index=stress_frame.index)
    leverage = _account_max_leverage(frame)
    mean_exposure = payload.get("mean_exposure")
    if mean_exposure is None:
        mean_exposure = float(pd.Series(frame["exposure"].to_numpy(dtype="float64")).mean())
    return {
        "deployed_cagr": float(payload["cagr"]),
        "deployed_mdd": float(payload["mdd"]),
        "deployed_stress_mdd": _drawdown_min(stress_equity, float(payload["capital"])),
        "deployed_max_leverage": float(leverage),
        "deployed_mean_exposure": float(mean_exposure),
    }


def _causality_ok(strategy_id: str) -> bool:
    canonical = resolve_strategy_id(strategy_id)
    specs = {
        "flow_mom_top20": FLOW_MOM_TOP20,
        "flow_mom_top40_control": FLOW_MOM_TOP40_CONTROL,
        "flow_mom_top20_growth": FLOW_MOM_TOP20_GROWTH,
    }
    spec = specs.get(canonical)
    if spec is None:
        return canonical == "flow_mom_top20"
    registered = {feature.name for feature in FEATURE_REGISTRY}
    if not all(m.name in registered for m in spec.members):
        return False
    from src.strategy.targets import build_strategy_targets

    index = pd.date_range("2021-01-01", periods=2400, freq="h", tz="UTC")
    symbols = tuple(f"S{i:02}" for i in range(40))
    rng = np.random.default_rng(20261008)
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.002, (2400, 40)), axis=0)), index=index, columns=symbols)
    volume = pd.DataFrame(rng.uniform(100_000, 300_000, (2400, 40)), index=index, columns=symbols)
    panels = {"close": close, "quote_vol": volume, "taker_buy_quote": volume * rng.uniform(0.3, 0.7, (2400, 40))}
    available = pd.DataFrame({symbol: index + pd.Timedelta(hours=1) for symbol in symbols}, index=index)
    daily_close = close.resample("1D").last()
    daily_volume = volume.resample("1D").sum()
    original = build_strategy_targets(panels, available, daily_close, daily_volume, symbols, market_close=close, strategy=spec)
    release_time = index[94 * 24 + spec.release_hour_utc]
    perturbed = {key: value.copy() for key, value in panels.items()}
    for value in perturbed.values():
        value.loc[value.index >= release_time] *= 7
    changed = build_strategy_targets(
        perturbed, available, daily_close, daily_volume, symbols, market_close=perturbed["close"], strategy=spec,
    )
    prefix = original.target_weights.index <= release_time.normalize() + pd.Timedelta(days=1)
    before = original.target_weights.loc[prefix]
    return bool(before.abs().to_numpy().sum() > 0 and before.equals(changed.target_weights.loc[prefix]))


def _declared_book(payload: dict[str, Any], release_id: str) -> bool:
    spec = {"flow_mom_top20": FLOW_MOM_TOP20, "flow_mom_top20_growth": FLOW_MOM_TOP20_GROWTH,
            "flow_mom_top40_control": FLOW_MOM_TOP40_CONTROL}.get(release_id)
    if spec is None:
        return False
    members = [{"name": member.name, "sign": member.sign} for member in spec.members]
    return bool(payload.get("breadth") == spec.breadth and payload.get("members") == members
                and payload.get("min_rank_symbols") == spec.min_rank_symbols
                and payload.get("design_data_cutoff") == spec.design_data_cutoff.isoformat())


def _withdrawal_days(payload: dict[str, Any]) -> int:
    if "roster_seat_days" not in payload:
        raise DataIntegrityError("run predates seat accounting")
    entries = payload.get("data_availability_withdrawals", [])
    if not isinstance(entries, list):
        raise DataIntegrityError("withdrawal accounting invalid")
    total = 0
    for entry in entries:
        if not isinstance(entry, dict) or type(entry.get("days")) is not int or entry["days"] < 0:
            raise DataIntegrityError("withdrawal accounting invalid")
        total += entry["days"]
    return total


def _withdrawn_seat_fraction(payload: dict[str, Any]) -> float:
    """Withdrawn seat-days over this run's own roster seat-days; fails closed on missing or invalid accounting."""
    withdrawn = _withdrawal_days(payload)
    seats = payload["roster_seat_days"]
    if type(seats) is not int or seats <= 0:
        raise DataIntegrityError("roster seat accounting invalid")
    return withdrawn / seats


def build_evaluation_inputs(
    *,
    strategy_id: str,
    unit_run: Path,
    account_run: Path,
    neighbor_runs: tuple[Path, ...] = (),
    holdout_run: Path | None = None,
) -> Any:
    """Assemble pure evaluation inputs from finished run directories (no live I/O)."""
    from src.evaluation.standard import EvaluationInputs
    from src.evaluation.trials import trial_population
    from src.strategy.release import load_release, releases_dir

    release = load_release(strategy_id)
    unit_payload, base, stress, participation, funding_by_symbol = _read_unit_run(Path(unit_run))
    if unit_payload.get("participation_basis") != release.criteria.participation_basis:
        raise DataIntegrityError("participation basis mismatch")
    deployed, stress_deployed, leverage, base_liq, stress_liq, breaches = _read_account_run(Path(account_run))
    account_payload = json.loads((Path(account_run) / "account.json").read_text(encoding="utf-8"))
    daily = pd.read_parquet(Path(unit_run) / "daily.parquet")
    columns = [column for column in daily if column.startswith("stress_funding_income_")]
    funding_daily = daily[columns].rename(columns=lambda column: column.removeprefix("stress_funding_income_")) if columns else None
    neighbors = tuple(_read_neighbor_stress(p) for p in neighbor_runs)
    holdout_returns: pd.Series | None = None
    holdout_window: tuple[pd.Timestamp, pd.Timestamp] | None = None
    if holdout_run is not None:
        holdout_payload = json.loads((Path(holdout_run) / "result.json").read_text(encoding="utf-8"))
        holdout_window = (
            pd.Timestamp(str(holdout_payload["evaluation_start"])).tz_convert("UTC"),
            pd.Timestamp(str(holdout_payload["evaluation_end"])).tz_convert("UTC"),
        )
        from src.evaluation.holdout import foreign_holdout_looks, holdout_look_recorded
        from src.strategy.release import strategy_signal_digest

        current_signal = strategy_signal_digest({
            "flow_mom_top20": FLOW_MOM_TOP20,
            "flow_mom_top20_growth": FLOW_MOM_TOP20_GROWTH,
            "flow_mom_top40_control": FLOW_MOM_TOP40_CONTROL,
        }[release.strategy_id])
        if holdout_payload.get("signal_digest") != current_signal:
            raise DataIntegrityError("signal digest mismatch")
        if unit_payload.get("signal_digest") != current_signal:
            raise DataIntegrityError("signal digest mismatch")
        if not holdout_look_recorded(release.strategy_id, current_signal, holdout_window):
            raise DataIntegrityError("holdout run has no matching journaled look")
        foreign = foreign_holdout_looks(release.strategy_id, current_signal, holdout_window)
        if foreign:
            seen_until = max(pd.Timestamp(str(row["window_end"])) for row in foreign)
            raise DataIntegrityError(
                f"holdout window was observed by another signal digest (through {seen_until.isoformat()}); "
                "acceptance needs data the current logic did not adapt to"
            )
        holdout_daily = pd.read_parquet(Path(holdout_run) / "daily.parquet")
        holdout_returns = _utc_series(
            pd.Series(holdout_daily["base_return"].to_numpy(dtype="float64"), index=holdout_daily.index),
            "holdout_returns",
        )
    discovery = (
        pd.Timestamp(str(unit_payload["evaluation_start"])).tz_convert("UTC"),
        pd.Timestamp(str(unit_payload["evaluation_end"])).tz_convert("UTC"),
    )
    import numpy as np

    base_arr = base.to_numpy(dtype="float64")
    skew = float(pd.Series(base_arr).skew())
    kurtosis = float(pd.Series(base_arr).kurt() + 3.0)
    population = trial_population(
        _family_of(release.strategy_id),
        path=releases_dir() / f"{_family_of(release.strategy_id)}.trials.jsonl",
        candidate_sharpe=float(base_arr.mean() / np.std(base_arr, ddof=1)) if np.std(base_arr, ddof=1) > 1e-12 else 0.0,
        candidate_n_obs=int(base.size),
        candidate_skew=skew if skew == skew else 0.0,
        candidate_kurtosis=kurtosis if kurtosis == kurtosis else 3.0,
    )
    payloads = [unit_payload]
    payloads.extend(json.loads((path / "result.json").read_text(encoding="utf-8")) for path in neighbor_runs)
    if holdout_run is not None:
        payloads.append(holdout_payload)
    withdrawn_fraction = max(_withdrawn_seat_fraction(payload) for payload in payloads)
    lake_ok = bool(
        all(payload.get("source_gap_excluded_count") == 0
            and payload.get("base_source_gaps", 0) == 0 and payload.get("stress_source_gaps", 0) == 0
            for payload in payloads)
        and withdrawn_fraction <= float(release.criteria.max_withdrawn_seat_fraction)
    )
    ledger_ok = unit_payload.get("ledger_certified") is True
    identity_ok = (
        _declared_book(unit_payload, release.strategy_id)
        and
        unit_payload.get("strategy_id") == release.strategy_id
        and unit_payload.get("name_clip") == release.sizing.get("name_clip")
        and unit_payload.get("exposure_multiplier") == 1.0
        and account_payload.get("capital") == release.target_capital_usdt
        and isinstance(account_payload.get("execution"), dict)
        and account_payload["execution"].get("mode") == "maker"
        and account_payload.get("evaluation_start") == unit_payload.get("evaluation_start")
        and account_payload.get("evaluation_end") == unit_payload.get("evaluation_end")
    )
    if holdout_run is not None:
        identity_ok = identity_ok and _declared_book(holdout_payload, release.strategy_id) and holdout_payload.get("ledger_certified") is True
    from src.cli.commands.backtest import _neighbor_specs
    from src.core.params import ACCOUNT_UNIT_REFERENCE_CAPITAL
    expected = _neighbor_specs(FLOW_MOM_TOP20)
    observed = []
    for path in neighbor_runs:
        neighbor_payload = json.loads((path / "result.json").read_text(encoding="utf-8"))
        observed.append((neighbor_payload.get("breadth"), neighbor_payload.get("members")))
        identity_ok = identity_ok and neighbor_payload.get("ledger_certified") is True
    declared = [(neighbor.breadth, [{"name": m.name, "sign": m.sign} for m in neighbor.members]) for neighbor in expected]
    if len(observed) != len(declared) or any(observed.count(item) != 1 for item in declared):
        identity_ok = False
    raw_scale = unit_payload.get("participation_scale")
    if raw_scale is None and not participation.empty:
        raise DataIntegrityError("participation scale not recorded")
    participation_scale = float(raw_scale) if raw_scale is not None else ACCOUNT_UNIT_REFERENCE_CAPITAL
    if not math.isfinite(participation_scale) or participation_scale <= 0.0:
        raise DataIntegrityError("participation scale must be a positive finite capital")
    return EvaluationInputs(
        strategy_id=release.strategy_id,
        spec_digest=release.spec_digest,
        discovery=discovery,
        holdout=holdout_window,
        design_data_cutoff=release.design_data_cutoff,
        base_returns=base,
        stress_returns=stress,
        funding_by_symbol=funding_by_symbol,
        participation=participation,
        ledger_certified=ledger_ok,
        lake_coverage_ok=lake_ok,
        causality_ok=_causality_ok(release.strategy_id),
        deployed_returns=deployed,
        deployed_stress_returns=stress_deployed,
        deployed_liquidated=base_liq,
        deployed_stress_liquidated=stress_liq,
        deployed_margin_breaches=breaches,
        deployed_max_leverage=leverage,
        participation_scale_to_deployed=release.target_capital_usdt * leverage / participation_scale,
        withdrawn_seat_fraction=withdrawn_fraction,
        neighbors=neighbors,
        trial_population=population,
        holdout_returns=holdout_returns,
        funding_income_daily=funding_daily,
        book_identity_ok=identity_ok,
    )


def _slice_deployed_metrics(
    frame: pd.DataFrame, stress_frame: pd.DataFrame, capital: float,
    start: pd.Timestamp, end: pd.Timestamp,
) -> dict[str, float]:
    index = frame.index
    if not isinstance(index, pd.DatetimeIndex):
        raise DataIntegrityError("account run lacks a daily index")
    if not index.equals(stress_frame.index):
        raise DataIntegrityError("account base/stress daily indexes differ")
    mask = (index >= start) & (index < end)
    positions = np.flatnonzero(np.asarray(mask))
    if positions.size == 0:
        raise DataIntegrityError("holdout account run has no days in slice")
    equity = frame["equity"].to_numpy(dtype="float64")
    stress_equity = stress_frame["equity"].to_numpy(dtype="float64")
    exposure = frame["exposure"].to_numpy(dtype="float64")
    if not np.isfinite(equity).all() or not np.isfinite(stress_equity).all() or not np.isfinite(exposure).all():
        raise DataIntegrityError("account equity and exposure must be finite")
    _deployed_from_equity(frame, capital, "account_slice_returns")
    _deployed_from_equity(stress_frame, capital, "account_slice_stress_returns")
    _account_max_leverage(frame)
    first = int(positions[0])
    last = int(positions[-1])
    before = float(capital) if first == 0 else float(equity[first - 1])
    stress_before = float(capital) if first == 0 else float(stress_equity[first - 1])
    if not math.isfinite(before) or before <= 0 or not math.isfinite(stress_before) or stress_before <= 0:
        raise DataIntegrityError("account slice start equity must be positive")
    deployed_return = float(equity[last] / before - 1.0)
    stress_return = float(stress_equity[last] / stress_before - 1.0)
    path = np.concatenate(([before], equity[first:last + 1]))
    running = np.maximum.accumulate(path)
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = np.where(running > 0, path / running, 1.0)
    mdd = float((relative - 1.0).min())
    return {
        "deployed_return": deployed_return,
        "deployed_mdd": mdd,
        "deployed_stress_return": stress_return,
        "mean_exposure": float(exposure[first:last + 1].mean()),
        "days": float(positions.size),
    }


def _holdout_account_informational(
    run_dir: Path,
    discovery: tuple[pd.Timestamp, pd.Timestamp],
    holdout: tuple[pd.Timestamp, pd.Timestamp],
    target_capital: float,
    signal_digest: str,
) -> dict[str, float]:
    payload = json.loads((Path(run_dir) / "account.json").read_text(encoding="utf-8"))
    if float(payload.get("capital", float("nan"))) != float(target_capital):
        raise DataIntegrityError("holdout account capital mismatch")
    if payload.get("signal_digest") != signal_digest:
        raise DataIntegrityError("signal digest mismatch")
    if str(payload.get("evaluation_start")) != discovery[0].isoformat():
        raise DataIntegrityError("holdout account run must start at the discovery start")
    if str(payload.get("evaluation_end")) != holdout[1].isoformat():
        raise DataIntegrityError("holdout account run must end at the holdout end")
    frame = pd.read_parquet(Path(run_dir) / "account_daily.parquet")
    stress_frame = pd.read_parquet(Path(run_dir) / "account_stress_daily.parquet")
    expected = pd.date_range(discovery[0], holdout[1], freq="D", inclusive="left")
    if not frame.index.equals(expected) or not stress_frame.index.equals(expected):
        raise DataIntegrityError("holdout account run must have continuous paired daily evidence")
    _survival_flags(payload)
    capital = float(payload["capital"])
    out: dict[str, float] = {}
    for prefix, window in (("holdout", holdout), ("discovery", discovery)):
        metrics = _slice_deployed_metrics(frame, stress_frame, capital, window[0], window[1])
        out[f"{prefix}_deployed_return"] = metrics["deployed_return"]
        out[f"{prefix}_deployed_mdd"] = metrics["deployed_mdd"]
        out[f"{prefix}_deployed_stress_return"] = metrics["deployed_stress_return"]
        out[f"{prefix}_mean_exposure"] = metrics["mean_exposure"]
        out[f"{prefix}_days"] = metrics["days"]
    return out


def run_evaluate_strategy_command(args: argparse.Namespace) -> None:
    """Print the verdict table, persist the evaluation envelope, and map verdicts to exits."""
    from src.evaluation.standard import evaluate_strategy
    from src.strategy.release import criteria_digest, load_release, record_acceptance
    from src.strategy.store import refuse_example_store

    refuse_example_store("strategy evaluation")
    strategy_id = str(args.strategy)
    release = load_release(strategy_id)
    inputs = build_evaluation_inputs(
        strategy_id=strategy_id,
        unit_run=Path(args.unit_run),
        account_run=Path(args.account_run),
        neighbor_runs=tuple(Path(p) for p in (args.neighbors or [])),
        holdout_run=Path(args.holdout_run) if args.holdout_run else None,
    )
    evaluation = evaluate_strategy(inputs, release.criteria)
    for check in evaluation.checks:
        print(f"{check.group:10s} {check.code:24s} value={check.value} threshold={check.threshold} " f"passed={check.passed} :: {check.reason}")  # noqa: T201
    print(f"verdict={evaluation.verdict} digest={evaluation.digest}")  # noqa: T201
    informational = _account_informational(Path(args.account_run))
    holdout_account_run = getattr(args, "holdout_account_run", None)
    if holdout_account_run:
        if inputs.holdout is None:
            raise DataIntegrityError("holdout account run requires a holdout run")
        from src.strategy.release import strategy_signal_digest

        informational.update(_holdout_account_informational(
            Path(holdout_account_run), inputs.discovery, inputs.holdout,
            release.target_capital_usdt, strategy_signal_digest({
                "flow_mom_top20": FLOW_MOM_TOP20,
                "flow_mom_top20_growth": FLOW_MOM_TOP20_GROWTH,
                "flow_mom_top40_control": FLOW_MOM_TOP40_CONTROL,
            }[release.strategy_id]),
        ))
    out_dir = BACKTESTS_DIR / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"{evaluation.strategy_id}_{stamp}.json"
    out_path.write_text(
        json.dumps(
            {
                "strategy_id": evaluation.strategy_id,
                "spec_digest": evaluation.spec_digest,
                "criteria_digest": evaluation.criteria_digest,
                "verdict": str(evaluation.verdict),
                "digest": evaluation.digest,
                "n_trials": evaluation.n_trials,
                "informational": informational,
                "checks": [
                    {
                        "code": c.code,
                        "group": c.group,
                        "passed": c.passed,
                        "value": c.value,
                        "threshold": c.threshold,
                        "reason": c.reason,
                    }
                    for c in evaluation.checks
                ],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    logger.info("[EVAL] evaluate strategy=%s verdict=%s digest=%s path=%s", evaluation.strategy_id, evaluation.verdict, evaluation.digest, out_path)
    if args.accept:
        if str(evaluation.verdict) != "accept":
            raise SystemExit(f"--accept refused: verdict is {evaluation.verdict}")
        if evaluation.spec_digest != release.spec_digest or evaluation.criteria_digest != criteria_digest(release.criteria):
            raise SystemExit("--accept refused: spec or criteria digest mismatch")
        record_acceptance(strategy_id, spec_digest=evaluation.spec_digest, evaluation_digest=evaluation.digest,
                          expected_criteria_digest=evaluation.criteria_digest)
    raise SystemExit(_EXIT_BY_VERDICT[str(evaluation.verdict)])


def run_evaluate_compare_command(args: argparse.Namespace) -> None:
    """Print the paired comparison, persist its envelope, and map the verdict to an exit code."""
    from src.evaluation.compare import compare_runs, load_account_run, load_comparison_criteria
    from src.evaluation.comparison_prereg import compare_with_prereg

    prereg_arg = getattr(args, "prereg", None)
    allow_policy_diff = list(getattr(args, "allow_policy_diff", None) or [])
    if prereg_arg is not None and (args.split is not None or allow_policy_diff):
        raise SystemExit("compare refused: --prereg excludes --split and --allow-policy-diff")
    baseline = load_account_run(Path(args.baseline_run))
    candidate = load_account_run(Path(args.candidate_run))
    test_end = pd.Timestamp(args.test_end) if args.test_end else None
    try:
        if prereg_arg is not None:
            if test_end is not None:
                raise DataIntegrityError("--prereg fixes the test window; omit --test-end")
            _prereg, result = compare_with_prereg(Path(prereg_arg), baseline, candidate)
        else:
            criteria = load_comparison_criteria(Path(args.criteria))
            split = pd.Timestamp(args.split) if args.split else None
            result = compare_runs(
                baseline, candidate, criteria, split=split, test_end=test_end,
                allowed_policy_diff=frozenset(allow_policy_diff),
            )
    except DataIntegrityError as exc:
        raise SystemExit(f"compare refused: {exc}") from exc
    for check in result.checks:
        print(f"{check.group:10s} {check.code:24s} value={check.value} threshold={check.threshold} " f"passed={check.passed} :: {check.reason}")  # noqa: T201
    print(f"verdict={result.verdict} digest={result.digest}")  # noqa: T201
    out_dir = BACKTESTS_DIR / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    out_path = out_dir / f"compare_{result.candidate}_{stamp}_{result.digest[:12]}.json"
    out_path.write_text(
        json.dumps(
            {
                "verdict": str(result.verdict),
                "digest": result.digest,
                "criteria_digest": result.criteria_digest,
                "baseline": result.baseline,
                "candidate": result.candidate,
                "split": result.split.isoformat(),
                "test_end": result.test_end.isoformat(),
                "reference_days": result.reference_days,
                "test_days": result.test_days,
                "baseline_account_sha256": result.baseline_account_sha256,
                "candidate_account_sha256": result.candidate_account_sha256,
                "baseline_daily_sha256": result.baseline_daily_sha256,
                "candidate_daily_sha256": result.candidate_daily_sha256,
                "prereg_digest": result.prereg_digest,
                "allowed_policy_diff": list(result.allowed_policy_diff),
                "checks": [
                    {"code": c.code, "group": c.group, "passed": c.passed, "value": c.value,
                     "threshold": c.threshold, "reason": c.reason}
                    for c in result.checks
                ],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    logger.info("[EVAL] compare baseline=%s candidate=%s verdict=%s digest=%s path=%s",
                result.baseline, result.candidate, result.verdict, result.digest, out_path)
    raise SystemExit(_EXIT_BY_COMPARISON[str(result.verdict)])


def _parse_pinned_policy(items: list[str]) -> dict[str, object]:
    pinned: dict[str, object] = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or not key or key in pinned:
            raise DataIntegrityError(f"--allow-policy-diff expects unique key=<json value>, got {item!r}")
        try:
            pinned[key] = json.loads(raw)
        except ValueError as exc:
            raise DataIntegrityError(f"--allow-policy-diff value is not JSON: {item!r}") from exc
    return pinned


def run_evaluate_compare_register_command(args: argparse.Namespace) -> None:
    """Freeze a comparison preregistration in the active private store and print its path and digest."""
    from src.evaluation.compare import load_comparison_criteria
    from src.evaluation.comparison_prereg import ComparisonPrereg, register_comparison
    from src.strategy.store import refuse_example_store

    try:
        refuse_example_store("comparison registration")
        pinned = _parse_pinned_policy(args.allow_policy_diff)
        baseline_pinned = _parse_pinned_policy(getattr(args, "baseline_policy", None) or [])
        split = pd.Timestamp(args.split)
        test_end = pd.Timestamp(args.test_end)
        model_dir = getattr(args, "candidate_ml_tilt_models", None)
        prefix: tuple[tuple[str, str], ...] = ()
        if model_dir is not None:
            from src.strategy.release import ml_tilt_manifest  # noqa: PLC0415

            prefix = tuple((str(b), str(h)) for b, h in ml_tilt_manifest(Path(model_dir))["ml_tilt_models"])
        prereg = ComparisonPrereg(
            name=args.name,
            strategy_id=args.strategy,
            criteria=load_comparison_criteria(Path(args.criteria)),
            baseline_definition_digest=args.baseline_digest,
            candidate_definition_digest=args.candidate_digest,
            allowed_policy_diff=tuple(sorted(pinned)),
            baseline_policy=baseline_pinned,
            candidate_policy=pinned,
            candidate_model_prefix=prefix,
            split=split if split.tzinfo is not None else split.tz_localize("UTC"),
            test_end=test_end if test_end.tzinfo is not None else test_end.tz_localize("UTC"),
            registered_at=pd.Timestamp.now(tz="UTC"),
        )
        path = register_comparison(prereg)
    except DataIntegrityError as exc:
        raise SystemExit(f"compare-register refused: {exc}") from exc
    print(f"path={path} digest={prereg.digest}")  # noqa: T201
    logger.info("[EVAL] compare-register name=%s digest=%s path=%s", prereg.name, prereg.digest, path)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bootstrap_provenance_ok(bootstrap: Path, account: dict[str, Any], manifest: dict[str, Any]) -> bool:
    """The bootstrap parquet must carry the replayed run's identity in its key-value metadata."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    try:
        raw = pq.read_metadata(bootstrap).metadata or {}
    except (OSError, ValueError):
        return False
    meta = {key.decode(): value.decode() for key, value in raw.items()}
    return (
        meta.get("ml_tilt_digest") == manifest["ml_tilt_digest"]
        and meta.get("execution") == "maker"
        and meta.get("strategy_id") == FLOW_MOM_TOP20.strategy_id
        and meta.get("evaluation_start") == account.get("evaluation_start")
        and meta.get("evaluation_end") == account.get("evaluation_end")
        and meta.get("risk_overlay_digest") == account.get("risk_overlay_digest")
    )


def _ml_tilt_checks(args: argparse.Namespace, account: dict[str, Any], manifest: dict[str, Any],
                    accepted_policy: str) -> dict[str, bool]:
    capital = account.get("capital")
    return {
        "strategy_id": account.get("strategy_id") == FLOW_MOM_TOP20.strategy_id,
        "ml_tilt_digest": account.get("ml_tilt_digest") == manifest["ml_tilt_digest"],
        "execution mode": account.get("execution", {}).get("mode") == "maker",
        "policy kind": account.get("policy", {}).get("kind") == "growth",
        "not liquidated": account.get("liquidated_at") is None,
        "stress not liquidated": account.get("stress_execution", {}).get("liquidated_at") is None,
        "no initial margin breaches": account.get("initial_margin_breaches") == 0,
        "execution policy": str(args.execution_policy) == accepted_policy,
        "capital": isinstance(capital, (int, float)) and not isinstance(capital, bool)
        and math.isfinite(capital) and capital > 0,
        "bootstrap provenance": _bootstrap_provenance_ok(Path(args.bootstrap), account, manifest),
    }


def _ml_tilt_evidence(args: argparse.Namespace) -> dict[str, Any]:
    """Validate the C1 evidence triple and return the acceptance block fields; raises SystemExit on any refusal."""
    from src.core.params import ACCOUNT_MEAN_HAIRCUT  # noqa: PLC0415
    from src.evaluation.compare import ComparisonVerdict, load_account_run  # noqa: PLC0415
    from src.evaluation.comparison_prereg import compare_with_prereg  # noqa: PLC0415
    from src.strategy.release import ML_TILT_PREREG_VERDICT_RELPATH, load_release, ml_tilt_manifest  # noqa: PLC0415
    from src.strategy.risk_overlays import signal_digest_with_overlay  # noqa: PLC0415
    from src.strategy.sizing import account_growth_policy  # noqa: PLC0415
    from src.strategy.store import strategy_store_root  # noqa: PLC0415

    bootstrap = Path(args.bootstrap)
    if bootstrap.suffix == ".enc":
        raise SystemExit("ml-tilt-accept refused: sealed bootstrap is not accepted, pass the plain parquet")
    release = load_release(FLOW_MOM_TOP20.strategy_id)
    if release.verdict != "accept":
        raise SystemExit("ml-tilt-accept refused: base release is not accepted")
    account_run = Path(args.account_run)
    account_path = account_run / "account.json"
    account_bytes = account_path.read_bytes()
    account = json.loads(account_bytes.decode("utf-8"))
    account_sha256 = hashlib.sha256(account_bytes).hexdigest()
    bootstrap_sha256 = _sha256_file(bootstrap)
    manifest = ml_tilt_manifest(Path(args.models))
    accepted_policy = str(release.sizing.get("execution_policy", ""))
    failed = [name for name, ok in _ml_tilt_checks(args, account, manifest, accepted_policy).items() if not ok]
    if failed:
        raise SystemExit(f"ml-tilt-accept refused: {', '.join(failed)} check failed")
    verdict_path = strategy_store_root() / ML_TILT_PREREG_VERDICT_RELPATH
    verdict = json.loads(verdict_path.read_text(encoding="utf-8"))
    if verdict["C1"]["PASS"] is not True:
        raise SystemExit("ml-tilt-accept refused: preregistered C1 verdict is not PASS")
    overlay_digest = account.get("risk_overlay_digest")
    if account.get("signal_digest") != signal_digest_with_overlay(manifest["ml_tilt_digest"], overlay_digest):
        raise SystemExit("ml-tilt-accept refused: account signal digest does not bind the ML tilt and overlay digests")
    if account.get("definition_digest") != signal_digest_with_overlay(manifest["ml_tilt_definition"], overlay_digest):
        raise SystemExit("ml-tilt-accept refused: account definition digest does not match the ML definition and overlay")
    raw_haircut = account["policy"]["mean_haircut"]
    if isinstance(raw_haircut, bool) or not isinstance(raw_haircut, (int, float)) or not math.isfinite(raw_haircut):
        raise SystemExit("ml-tilt-accept refused: account policy mean_haircut must be a finite number")
    mean_haircut = float(raw_haircut)
    live_policy = {key: value for key, value in asdict(account_growth_policy()).items() if key != "mean_haircut"}
    if {key: value for key, value in account["policy"].items() if key != "mean_haircut"} != live_policy:
        raise SystemExit("ml-tilt-accept refused: account policy differs from the live growth policy beyond mean_haircut")
    beyond_c1 = overlay_digest is not None or mean_haircut != ACCOUNT_MEAN_HAIRCUT
    baseline_arg = getattr(args, "baseline_run", None)
    prereg_arg = getattr(args, "comparison_prereg", None)
    if (baseline_arg is None) != (prereg_arg is None):
        raise SystemExit("ml-tilt-accept refused: --baseline-run and --comparison-prereg must be given together")
    if beyond_c1 and baseline_arg is None:
        raise SystemExit("ml-tilt-accept refused: beyond-C1 book requires --baseline-run and --comparison-prereg")
    comparison_digest: str | None = None
    comparison_prereg_sha: str | None = None
    if baseline_arg is not None and prereg_arg is not None:
        baseline = load_account_run(Path(baseline_arg))
        candidate = load_account_run(account_run)
        if candidate.account_sha256 != account_sha256:
            raise SystemExit("ml-tilt-accept refused: account run changed during acceptance")
        prereg, comparison = compare_with_prereg(
            Path(prereg_arg), baseline, candidate, require_post_registration_look=True,
        )
        if prereg.split < max(candidate.design_data_cutoff, release.design_data_cutoff):
            raise SystemExit("ml-tilt-accept refused: preregistered test window must start at or after the design cutoff")
        prefix = [list(item) for item in prereg.candidate_model_prefix]
        if not prefix or [list(map(str, m)) for m in manifest["ml_tilt_models"][: len(prefix)]] != prefix:
            raise SystemExit("ml-tilt-accept refused: model set does not keep the models pinned at registration")
        if "mean_haircut" not in prereg.allowed_policy_diff:
            raise SystemExit("ml-tilt-accept refused: comparison prereg must pin mean_haircut for both runs")
        if comparison.verdict != ComparisonVerdict.PASS:
            raise SystemExit(f"ml-tilt-accept refused: preregistered comparison verdict is {comparison.verdict}")
        comparison_digest = comparison.digest
        comparison_prereg_sha = _sha256_file(Path(prereg_arg))
    if _sha256_file(bootstrap) != bootstrap_sha256:
        raise SystemExit("ml-tilt-accept refused: bootstrap changed during acceptance")
    return {
        "definition_digest": manifest["ml_tilt_definition"],
        "models": [(boundary, sha) for boundary, sha in manifest["ml_tilt_models"]],
        "unit_bootstrap_sha256": bootstrap_sha256,
        "target_capital_usdt": float(account["capital"]),
        "execution_policy": accepted_policy,
        "account_run": account_run.name,
        "account_sha256": account_sha256,
        "account_ml_tilt_digest": manifest["ml_tilt_digest"],
        "prereg_verdict_sha256": _sha256_file(verdict_path),
        "accepted_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "risk_overlay_digest": overlay_digest,
        "mean_haircut": mean_haircut,
        "comparison_digest": comparison_digest,
        "comparison_prereg_sha256": comparison_prereg_sha,
    }


def run_ml_tilt_accept_command(args: argparse.Namespace) -> None:
    """Print the ML tilt acceptance block; with --write, record it into the active store release."""
    from src.common.errors import DataIntegrityError  # noqa: PLC0415
    from src.strategy.release import MlTiltAcceptance, record_ml_tilt_acceptance  # noqa: PLC0415
    from src.strategy.store import refuse_example_store  # noqa: PLC0415

    try:
        refuse_example_store("ml tilt acceptance")
        fields = _ml_tilt_evidence(args)
        block = {**fields, "models": [list(pair) for pair in fields["models"]]}
        acceptance = MlTiltAcceptance(**{**fields, "models": tuple(fields["models"])})
    except (DataIntegrityError, OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"ml-tilt-accept refused: {exc}") from exc
    print(json.dumps(block, indent=2, sort_keys=True))  # noqa: T201
    if not args.write:
        return
    try:
        record_ml_tilt_acceptance(FLOW_MOM_TOP20.strategy_id, acceptance)
    except DataIntegrityError as exc:
        raise SystemExit(f"ml-tilt-accept refused: {exc}") from exc
    logger.info(
        "[EVAL] ml-tilt-accept written definition=%s models=%d account=%s",
        acceptance.definition_digest[:12],
        len(acceptance.models),
        acceptance.account_sha256[:12],
    )
