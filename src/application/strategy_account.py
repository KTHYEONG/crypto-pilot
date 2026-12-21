"""Strategy-book account replay and growth-exposure derivation services (research only, no live artifact)."""

from __future__ import annotations

__all__ = ["AccountReplayError", "build_account_replay_inputs"]

import dataclasses
import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from src.application.strategy_account_persist import (
    AccountReplayError,
    AccountReplayReport,
    _account_headlines,
    _persist_account_run,
)
from src.common.errors import DataIntegrityError
from src.common.paths import FUTURES_DATA_DIR
from src.core.params import (
    ACCOUNT_DEFAULT_CAPITAL_USDT,
    ACCOUNT_IMPACT_Y,
    ACCOUNT_MAKER_FEE_BPS,
    ACCOUNT_PASSIVE_WINDOW_BARS,
    ACCOUNT_RECON_CAGR_TOLERANCE,
    ACCOUNT_RECON_MDD_TOLERANCE,
    ACCOUNT_TAKER_FEE_BPS,
    ACCOUNT_UNIT_REFERENCE_CAPITAL,
    COMMITTEE_GROWTH_HORIZON_YEARS,
    COMMITTEE_GROWTH_N_PATHS,
    EXPOSURE_SCAN_GAP_THRESHOLD,
    EXPOSURE_SCAN_GRID,
    EXPOSURE_SCAN_MEAN_HAIRCUT,
    EXPOSURE_SCAN_PLATEAU_TOLERANCE,
    EXPOSURE_SCAN_SEED,
    NULL_BOOTSTRAP_MEAN_BLOCK_DAYS,
    SETTLEMENT_PRICE_STRESS_HAIRCUT_BPS,
    STRESS_COST_MULTIPLIER,
)
from src.core.resources import MhsMemoryBudget
from src.strategy.risk_overlays import VolAwareClipConfig, vol_aware_clip_digest
from src.strategy.targets import FLOW_MOM_TOP20_ACCOUNT_UNIT, StrategySpec, resolve_strategy_id, strategy_id_matches

if TYPE_CHECKING:
    from src.core.types import ExecutionSpec
    from src.engine.account_ledger import AccountMarkPanels

_logger = logging.getLogger(__name__)


def strategy_execution_specs() -> tuple[ExecutionSpec, ExecutionSpec]:
    """Registered six/eighteen-basis-point base/stress cost pair with the submit-bar anchor.

    Every order is sized and priced from the last mark published before it is sent, so both
    cases use `decision_anchor="submit_bar"`. Shared by the strategy backtest command and the
    account replay so both price the same book identically.

    Returns:
        `(base, stress)` where base is 5 bps taker fee + 1 bp slippage and stress widens
        slippage to 13 bps.
    """
    from src.core.types import ExecutionSpec

    base = dataclasses.replace(ExecutionSpec(), taker_fee_bps=5.0, taker_slippage_bps=1.0, decision_anchor="submit_bar")
    stress = dataclasses.replace(
        base, taker_slippage_bps=13.0, settlement_price_haircut_bps=SETTLEMENT_PRICE_STRESS_HAIRCUT_BPS
    )
    return base, stress


@dataclass(frozen=True, slots=True)
class AccountReplayRequest:
    """Typed controls for one strategy-book account replay.

    `runs_root` and `venue_rules_root` are explicit so the caller (CLI) owns the process-wide
    path constants and tests can redirect them; the catalog read for reconciliation and the
    catalog append both resolve to `runs_root.parent.parent / "index.jsonl"`.
    """

    source_start: pd.Timestamp
    evaluation_start: pd.Timestamp
    evaluation_end: pd.Timestamp
    runs_root: Path
    venue_rules_root: Path
    policy: Literal["growth", "fixed"] = "growth"
    execution: Literal["taker", "maker"] = "taker"
    capital: float = ACCOUNT_DEFAULT_CAPITAL_USDT
    impact_y: float = ACCOUNT_IMPACT_Y
    fixed_exposure: float | None = None
    apply_order_filters: bool = True
    venue_rules: Path | None = None
    data_root: Path | None = None
    memory_budget: MhsMemoryBudget | None = None
    export_unit_returns: Path | None = None
    ml_tilt_model_dir: Path | None = None
    expected_ml_tilt_digest: str | None = None
    vol_aware_clip: VolAwareClipConfig | None = None
    kelly_mean_haircut: float | None = None


def validate_account_replay_request(request: AccountReplayRequest) -> None:
    """Validate account controls before any I/O.

    Args:
        request: Typed account controls.
    Returns:
        None when the request satisfies the run contract.
    Raises:
        ValueError: Non-request input, naive or non-ordered timestamps (require
            source_start < evaluation_start < evaluation_end, all UTC-aware), unknown policy or
            execution, `policy == "fixed"` without `fixed_exposure`, non-finite or non-positive
            `fixed_exposure` or `capital`, or a non-Path `runs_root` / `venue_rules_root`.
    """
    if not isinstance(request, AccountReplayRequest):
        raise ValueError(f"request must be AccountReplayRequest, got {request!r}")
    for label in ("source_start", "evaluation_start", "evaluation_end"):
        value = getattr(request, label)
        if not isinstance(value, pd.Timestamp) or value.tzinfo is None:
            raise ValueError(f"{label} must be a timezone-aware Timestamp, got {value!r}")
    source = request.source_start.tz_convert("UTC")
    start = request.evaluation_start.tz_convert("UTC")
    end = request.evaluation_end.tz_convert("UTC")
    if not source < start < end:
        raise ValueError(f"require source_start < evaluation_start < evaluation_end, got {source} {start} {end}")
    if request.policy not in ("growth", "fixed"):
        raise ValueError(f"policy must be 'growth' or 'fixed', got {request.policy!r}")
    if request.ml_tilt_model_dir is not None and not isinstance(request.ml_tilt_model_dir, Path):
        raise ValueError(f"ml_tilt_model_dir must be a Path or None, got {request.ml_tilt_model_dir!r}")
    if request.execution not in ("taker", "maker"):
        raise ValueError(f"execution must be 'taker' or 'maker', got {request.execution!r}")
    if request.policy == "fixed" and request.fixed_exposure is None:
        raise ValueError("fixed_exposure is required with policy 'fixed'")
    if request.kelly_mean_haircut is not None and not (
        math.isfinite(request.kelly_mean_haircut) and 0.0 <= request.kelly_mean_haircut < 1.0
    ):
        raise ValueError(f"kelly_mean_haircut must be finite in [0, 1), got {request.kelly_mean_haircut!r}")
    if request.fixed_exposure is not None:
        exposure = request.fixed_exposure
        if isinstance(exposure, bool) or not isinstance(exposure, (int, float)) or not math.isfinite(float(exposure)) or not float(exposure) > 0:
            raise ValueError(f"fixed_exposure must be a positive finite exposure, got {exposure!r}")
    capital = request.capital
    if isinstance(capital, bool) or not isinstance(capital, (int, float)) or not math.isfinite(float(capital)) or not float(capital) > 0:
        raise ValueError(f"capital must be a positive finite capital, got {capital!r}")
    for label in ("runs_root", "venue_rules_root"):
        value = getattr(request, label)
        if not isinstance(value, Path):
            raise ValueError(f"{label} must be a Path, got {value!r}")


def reconcile_unit_reference(
    reference: dict[str, Any] | None,
    *,
    unit_cagr: float,
    unit_mdd: float,
) -> dict[str, Any]:
    """Compare the unit-exposure reference ledger against the latest same-book canonical row.

    The unit ledger (exposure 1, no order filters, no impact, reference capital) replays the
    same book as the canonical 3m strategy run, so its CAGR and 3m-close drawdown must agree
    within the registered tolerances. Disagreement is disclosed, never fatal: the account run
    is research evidence and the reference may legitimately be absent.

    Args:
        reference: Catalog row returned by the same-book lookup (with `name_clip` and
            `exposure_multiplier` merged from its result), or None when no same-book run exists.
        unit_cagr: Unit ledger CAGR over the evaluation window.
        unit_mdd: Unit ledger intraday (3m close path) max drawdown magnitude, >= 0.
    Returns:
        Reconciliation record with status `missing_reference` (reference None), `ok` (both gaps
        present and within `ACCOUNT_RECON_CAGR_TOLERANCE` / `ACCOUNT_RECON_MDD_TOLERANCE`) or
        `mismatch` (either gap missing or outside tolerance).
    Raises:
        ValueError, TypeError, OverflowError: `base_cagr` or `base_max_drawdown` is present but
            not convertible to float.
    """
    base_record: dict[str, Any] = {
        "fixed_exposure": 1.0,
        "capital": ACCOUNT_UNIT_REFERENCE_CAPITAL,
        "order_filters": False,
        "impact_y": 0.0,
        "cagr": unit_cagr,
        "mdd": unit_mdd,
        "mdd_convention": "magnitude",
        "mdd_definition": "3m_close_path",
        "cagr_tolerance": ACCOUNT_RECON_CAGR_TOLERANCE,
        "mdd_tolerance": ACCOUNT_RECON_MDD_TOLERANCE,
    }
    if reference is None:
        return {**base_record, "status": "missing_reference", "reference_canonical": None, "cagr_gap": None, "mdd_gap": None}
    base_cagr = reference.get("base_cagr")
    base_mdd = reference.get("base_max_drawdown")
    cagr_gap = None if base_cagr is None else unit_cagr - float(base_cagr)
    mdd_gap = None if base_mdd is None else unit_mdd - abs(float(base_mdd))
    status = "ok"
    if cagr_gap is None or abs(cagr_gap) > ACCOUNT_RECON_CAGR_TOLERANCE or mdd_gap is None or abs(mdd_gap) > ACCOUNT_RECON_MDD_TOLERANCE:
        status = "mismatch"
    return {
        **base_record,
        "status": status,
        "reference_canonical": {
            "strategy_id": reference.get("strategy_id"),
            "run_dir": reference.get("run_dir"),
            "evaluation_start": reference.get("evaluation_start"),
            "evaluation_end": reference.get("evaluation_end"),
            "base_cagr": reference.get("base_cagr"),
            "base_max_drawdown": reference.get("base_max_drawdown"),
            "name_clip": reference.get("name_clip"),
            "exposure_multiplier": reference.get("exposure_multiplier"),
        },
        "cagr_gap": cagr_gap,
        "mdd_gap": mdd_gap,
    }


def _latest_same_book_reference(
    index_path: Path,
    *,
    execution: str,
    strategy: StrategySpec,
    evaluation_start: pd.Timestamp,
    evaluation_end: pd.Timestamp,
    ml_tilt_digest: str | None = None,
    risk_overlay_digest: str | None = None,
) -> dict[str, Any] | None:
    """Latest canonical strategy backtest run (``mhs_frozen``) of the exact book the account ledger replays.

    A reference must share the strategy id, execution mode, evaluation window, name clip and
    exposure multiplier; the last two live only in the run's ``result.json`` (resolved against
    the catalog directory), so rows whose result is missing or unreadable are skipped
    (persisted ids resolve through ``resolve_strategy_id``). Returns the catalog row,
    or None when no run of the same book exists.
    """
    if not index_path.is_file():
        return None
    reference: dict[str, Any] | None = None
    for line in index_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError("catalog row is not a JSON object")
        if record.get("kind") != "mhs_frozen":
            continue
        if not strategy_id_matches(record.get("strategy_id"), strategy.strategy_id):
            continue
        if record.get("execution", "taker") != execution:
            continue
        try:
            row_start = pd.Timestamp(record["evaluation_start"]).tz_convert("UTC")
            row_end = pd.Timestamp(record["evaluation_end"]).tz_convert("UTC")
        except (KeyError, ValueError, TypeError):
            continue
        if row_start != evaluation_start or row_end != evaluation_end:
            continue
        run_dir = record.get("run_dir")
        if not isinstance(run_dir, str):
            continue
        try:
            payload = json.loads((index_path.parent / run_dir / "result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            raise ValueError("reference result is not a JSON object")
        if payload.get("name_clip") != strategy.name_clip:
            continue
        if payload.get("exposure_multiplier") != strategy.exposure_multiplier:
            continue
        if payload.get("ml_tilt_digest") != ml_tilt_digest:
            continue
        if payload.get("risk_overlay_digest") != risk_overlay_digest:
            continue
        reference = {**record, "name_clip": payload.get("name_clip"), "exposure_multiplier": payload.get("exposure_multiplier")}
    return reference


def _account_execution_kwargs(execution: str) -> dict[str, Any]:
    """Maker/taker execution kwargs shared by the unit and account replays."""
    if execution == "maker":
        return {
            "execution": "maker",
            "maker_fee_bps": ACCOUNT_MAKER_FEE_BPS,
            "passive_window_bars": ACCOUNT_PASSIVE_WINDOW_BARS,
        }
    return {"execution": "taker"}


def _resolve_account_venue(request: AccountReplayRequest) -> tuple[Any, Path]:
    """Resolve the venue snapshot for one account replay."""
    from src.market_data.binance.venue_rules import latest_venue_rule_snapshot, load_venue_rule_snapshot

    try:
        venue_path = Path(request.venue_rules) if request.venue_rules is not None else latest_venue_rule_snapshot(request.venue_rules_root)
        rules = load_venue_rule_snapshot(venue_path)
    except (DataIntegrityError, FileNotFoundError, NotADirectoryError, OSError, ValueError) as exc:
        raise AccountReplayError(f"missing venue snapshot ({exc}); run data collect venue-rules first") from exc
    return rules, venue_path


def _build_account_candidate(request: AccountReplayRequest) -> tuple[Any, Any, Any, str | None]:
    """Build the unlevered account-unit candidate and its assembled replay inputs."""
    from src.engine.account_sources import assemble_account_inputs
    from src.engine.backtest_evidence import StrategyReportPeriod
    from src.engine.strategy_backtest import StrategyBacktestRequest, build_request_targets
    base_spec, stress_spec = strategy_execution_specs()
    try:
        strategy_request = StrategyBacktestRequest(
            source_start=request.source_start, evaluation_start=request.evaluation_start,
            evaluation_end=request.evaluation_end, strategy=FLOW_MOM_TOP20_ACCOUNT_UNIT,
            initial_equity=request.capital, base_spec=base_spec, stress_spec=stress_spec,
            report_periods=(
                StrategyReportPeriod(
                    label="evaluation",
                    start=request.evaluation_start.normalize(),
                    end=(request.evaluation_end - pd.Timedelta(days=1)).normalize(),
                ),
            ),
            data_root=request.data_root, memory_budget=request.memory_budget,
            execution_bound="OHLCV_IMMEDIATE_TAKER",
            ml_tilt_model_dir=request.ml_tilt_model_dir,
            vol_aware_clip=request.vol_aware_clip,
        )
    except (DataIntegrityError, ValueError) as exc:
        raise AccountReplayError(f"invalid account replay request: {exc}") from exc
    try:
        candidate, context = build_request_targets(strategy_request)
        parts = assemble_account_inputs(candidate, context)
    except (DataIntegrityError, ValueError, OSError) as exc:
        raise AccountReplayError(f"account replay failed: {exc}") from exc
    overlay_digest = vol_aware_clip_digest(request.vol_aware_clip) if request.vol_aware_clip is not None else None
    return strategy_request.strategy, parts, context.ml_tilt_digest, overlay_digest


def build_account_replay_inputs(request: AccountReplayRequest) -> tuple[pd.DataFrame, AccountMarkPanels, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]:
    """Public accessor for the assembled account replay inputs `(unit_weights, marks, funding_cum, adv, daily_sigma, anchor_times)`; raises AccountReplayError."""
    from typing import cast

    return cast("tuple[pd.DataFrame, AccountMarkPanels, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DatetimeIndex]", _build_account_candidate(request)[1])


def _replay_account_ledgers(request: AccountReplayRequest, parts: Any, rules: Any, policy: Any) -> tuple[Any, Any, Any]:
    """Replay the unit reference, then paired accounts with base and stressed taker costs.

    Both accounts consume the same causal unit history, venue rules and sizing
    policy. Stress triples taker crossing cost, including maker fallback, while
    maker fees and the impact model stay fixed. Account equity evolves separately.
    """
    from src.engine.account_ledger import replay_account

    unit_weights, marks, funding_cum, adv, daily_sigma, anchor_times = parts
    execution_kwargs = _account_execution_kwargs(request.execution)
    try:
        unit_policy = dataclasses.replace(policy, kind="fixed", exposure_max=1.0, impact_y=0.0)
        unit = replay_account(
            unit_weights, marks, funding_cum, adv, daily_sigma, rules, unit_policy,
            anchor_times=anchor_times, capital=ACCOUNT_UNIT_REFERENCE_CAPITAL,
            taker_fee_bps=ACCOUNT_TAKER_FEE_BPS, apply_order_filters=False, **execution_kwargs,
        )
    except (DataIntegrityError, ValueError) as exc:
        raise AccountReplayError(f"account replay failed: unit reference {exc}") from exc
    if unit.liquidated_at is not None:
        raise AccountReplayError(f"account replay failed: unit reference liquidated at {unit.liquidated_at}")
    try:
        result = replay_account(
            unit_weights, marks, funding_cum, adv, daily_sigma, rules, policy,
            anchor_times=anchor_times, capital=request.capital,
            taker_fee_bps=ACCOUNT_TAKER_FEE_BPS, apply_order_filters=request.apply_order_filters,
            unit_equity=unit.daily_equity, **execution_kwargs,
        )
    except (DataIntegrityError, ValueError) as exc:
        raise AccountReplayError(f"account replay failed: {exc}") from exc
    try:
        stress = replay_account(
            unit_weights, marks, funding_cum, adv, daily_sigma, rules, policy,
            anchor_times=anchor_times, capital=request.capital,
            taker_fee_bps=ACCOUNT_TAKER_FEE_BPS * STRESS_COST_MULTIPLIER,
            apply_order_filters=request.apply_order_filters,
            unit_equity=unit.daily_equity, **execution_kwargs,
        )
    except (DataIntegrityError, ValueError) as exc:
        raise AccountReplayError(f"account replay failed: stress {exc}") from exc
    return unit, result, stress


def _reconcile_account_unit(
    request: AccountReplayRequest, strategy: Any, unit: Any, ml_tilt_digest: str | None = None,
    risk_overlay_digest: str | None = None,
) -> dict[str, Any]:
    """Reconcile the unit ledger against the latest same-book canonical row."""
    unit_cagr, _, _ = _account_headlines(unit.daily_equity, ACCOUNT_UNIT_REFERENCE_CAPITAL)
    unit_mdd = unit.intraday_max_drawdown
    try:
        index_path = request.runs_root.parent.parent / "index.jsonl"
        reference = _latest_same_book_reference(
            index_path, execution=request.execution, strategy=strategy,
            evaluation_start=request.evaluation_start, evaluation_end=request.evaluation_end,
            ml_tilt_digest=ml_tilt_digest, risk_overlay_digest=risk_overlay_digest,
        )
        reconciliation = reconcile_unit_reference(reference, unit_cagr=unit_cagr, unit_mdd=unit_mdd)
        if reconciliation["status"] == "missing_reference":
            _logger.warning(
                "[EVAL] account-replay reconciliation status=%s cagr_gap=%s mdd_gap=%s",
                "missing_reference", None, None,
            )
        elif reconciliation["status"] == "mismatch":
            cagr_gap = reconciliation["cagr_gap"]
            mdd_gap = reconciliation["mdd_gap"]
            _logger.warning(
                "[EVAL] account-replay reconciliation status=%s cagr_gap=%.4f mdd_gap=%.4f",
                "mismatch",
                float(cagr_gap) if cagr_gap is not None else float("nan"),
                float(mdd_gap) if mdd_gap is not None else float("nan"),
            )
        return reconciliation
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        _logger.warning(
            "[EVAL] account-replay reconciliation status=failed error_type=%s error=%s",
            type(exc).__name__, exc,
        )
        return {"status": "failed", "error": str(exc), "error_type": type(exc).__name__}


def run_account_replay(request: AccountReplayRequest) -> AccountReplayReport:
    """Replay the strategy account-unit book as one real account and persist account-scale evidence.

    Builds the unlevered store-clipped `FLOW_MOM_TOP20_ACCOUNT_UNIT` candidate and first
    replays it as the unit-exposure reference ledger. That ledger supplies the causal posterior
    moments the growth policy sizes from and anchors reconciliation against the canonical 3m
    ledger, so its failure or liquidation invalidates the account run. The account is then
    replayed with the requested policy, execution model and venue snapshot (venue rules are
    applied retroactively and disclosed as such). A separate stress account triples taker
    crossing costs using the same causal unit history and policy. Under maker execution all ledgers use the
    canonical strict passive rule and reconciliation only references a same-execution canonical
    run.

    Args:
        request: Validated account controls and explicit run/venue roots.
    Returns:
        Report naming the fresh run directory, the persisted `account.json` mapping and the
        account ledger result.
    Raises:
        ValueError: `validate_account_replay_request` rejects the request (before any I/O).
        AccountReplayError: Missing/invalid venue snapshot, invalid strategy request, source
            assembly failure, unit reference replay failure or liquidation, account replay
            failure, or artifact persistence failure (`OSError`). No run directory exists after
            any failure raised before persistence.
    """
    validate_account_replay_request(request)
    rules, venue_path = _resolve_account_venue(request)
    strategy, parts, ml_tilt_digest, overlay_digest = _build_account_candidate(request)
    if request.expected_ml_tilt_digest is not None and ml_tilt_digest != request.expected_ml_tilt_digest:
        raise AccountReplayError("ml tilt models changed between the holdout journal and the account replay")
    from src.engine.strategy_backtest import definition_signal_digest  # noqa: PLC0415

    # Same store read window as the ML digest above, before the long ledger replay.
    definition_digest = definition_signal_digest(
        strategy, ml_tilt=request.ml_tilt_model_dir is not None, risk_overlay_digest=overlay_digest,
    )
    from src.strategy.sizing import account_growth_policy

    growth_base = account_growth_policy(impact_y=request.impact_y)
    if request.kelly_mean_haircut is not None:
        growth_base = dataclasses.replace(growth_base, mean_haircut=request.kelly_mean_haircut)
    if request.policy == "growth":
        policy = growth_base
    else:
        assert request.fixed_exposure is not None
        policy = dataclasses.replace(growth_base, kind="fixed", exposure_max=request.fixed_exposure)
    unit, result, stress = _replay_account_ledgers(request, parts, rules, policy)
    reconciliation = _reconcile_account_unit(request, strategy, unit, ml_tilt_digest, overlay_digest)
    return _persist_account_run(
        request, strategy, policy, unit, result, reconciliation,
        stress=stress, rules_captured_at=rules.captured_at.isoformat(), venue_path=str(venue_path),
        ml_tilt_digest=ml_tilt_digest, risk_overlay_digest=overlay_digest, definition_digest=definition_digest,
    )


@dataclass(frozen=True, slots=True)
class ExposureScanRequest:
    """Inputs for re-deriving the growth exposure rung of one finished strategy run."""

    run_dir: Path
    data_root: Path | None = None
    memory_budget: MhsMemoryBudget | None = None


@dataclass(frozen=True, slots=True)
class StrategyRunArtifacts:
    """Ledger evidence of one finished strategy run, unlevered to exposure 1.0.

    Identity fields are carried verbatim from `result.json` (no coercion) so the derived
    `exposure.json` stays byte-identical to the evidence it was derived from.
    """

    strategy_id: str
    execution_bound: str
    breadth: int
    exposure_multiplier: float
    source_start: pd.Timestamp
    evaluation_start: pd.Timestamp
    evaluation_end: pd.Timestamp
    unit_returns: pd.Series
    unit_max_weight: float


@dataclass(frozen=True, slots=True)
class ExposureScanReport:
    """Persisted exposure derivation: final `exposure.json` path and its exact mapping."""

    path: Path
    payload: dict[str, Any]


def load_strategy_run_artifacts(run_dir: Path) -> StrategyRunArtifacts:
    """Read and unlever a strategy run's `result.json` and `daily.parquet`.

    Unit returns are `daily["base_return"] / exposure_multiplier` and the unit max name weight
    is `mean(daily["max_name_weight"]) / exposure_multiplier`; both are linear rescalings of
    the levered ledger (residual drift/cost nonlinearity is accepted and disclosed in
    `exposure.json`).

    Args:
        run_dir: Existing strategy run directory.
    Returns:
        Parsed identity and unlevered evidence (persisted ids resolve to canonical).
    Raises:
        OSError, ValueError, KeyError, TypeError: Missing, unreadable or malformed artifacts.
    """
    payload = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    daily = pd.read_parquet(run_dir / "daily.parquet")
    exposure_multiplier = float(payload["exposure_multiplier"])
    return StrategyRunArtifacts(
        strategy_id=resolve_strategy_id(payload["strategy_id"]),
        execution_bound=payload["execution_bound"],
        breadth=payload["breadth"],
        exposure_multiplier=exposure_multiplier,
        source_start=pd.Timestamp(payload["source_start"]).tz_convert("UTC"),
        evaluation_start=pd.Timestamp(payload["evaluation_start"]).tz_convert("UTC"),
        evaluation_end=pd.Timestamp(payload["evaluation_end"]).tz_convert("UTC"),
        unit_returns=daily["base_return"] / exposure_multiplier,
        unit_max_weight=float(daily["max_name_weight"].mean() / exposure_multiplier),
    )


def derive_growth_exposure(
    artifacts: StrategyRunArtifacts,
    *,
    run_name: str,
    daily_close: pd.DataFrame,
    daily_quote_volume: pd.DataFrame,
    census: tuple[str, ...],
    excluded_symbols: frozenset[str],
) -> dict[str, Any]:
    """Solve the stressed log-growth exposure curve for one strategy run's unit evidence.

    The PIT roster is built from source start (preserving 30-day liquidity and 90-day
    seasoning warm-up) with no trading-exclusion filter, then cut to the evaluation window.
    Only structurally excluded (see `structurally_excluded_symbols`) symbols feed the gap sample: every other
    symbol's crashes already occurred inside the ledger's realized returns, so re-adding them
    would double-count the same risk. An empty exclusion set yields an empty `GapSample`
    without invoking the sampler on a zero-column frame.

    Args:
        artifacts: Unlevered run evidence.
        run_name: Run directory name recorded as `run_dir`.
        daily_close: Daily last close, float64, from source start to evaluation end.
        daily_quote_volume: Daily summed quote volume (`min_count=1`), float64, same shape.
        census: Panel column order.
        excluded_symbols: Structurally excluded symbols (registry DELISTED).
    Returns:
        The `exposure.json` mapping with every key except `created_at`.
    Raises:
        ValueError: Roster construction or the solver rejects the inputs
            (including `DataIntegrityError`).
    """
    from src.evaluation.exposure import GapSample, roster_gap_sample, solve_log_growth_exposure
    from src.strategy.universe import build_pit_roster

    roster = build_pit_roster(
        daily_close, daily_quote_volume, census, breadth=artifacts.breadth, blocked_decisions=None,
    )
    in_window = (daily_close.index >= artifacts.evaluation_start) & (daily_close.index < artifacts.evaluation_end)
    gap_symbols = [s for s in census if s in excluded_symbols]
    gaps = (
        roster_gap_sample(
            daily_close.loc[in_window, gap_symbols], roster.loc[in_window, gap_symbols],
            threshold=EXPOSURE_SCAN_GAP_THRESHOLD,
        )
        if gap_symbols
        else GapSample(magnitudes=np.empty(0, dtype="float64"), events_per_year=0.0)
    )
    solution = solve_log_growth_exposure(
        artifacts.unit_returns,
        max_name_weight=artifacts.unit_max_weight,
        gaps=gaps,
        mean_haircut=EXPOSURE_SCAN_MEAN_HAIRCUT,
        grid=EXPOSURE_SCAN_GRID,
        plateau_tolerance=EXPOSURE_SCAN_PLATEAU_TOLERANCE,
        n_paths=COMMITTEE_GROWTH_N_PATHS,
        horizon_years=COMMITTEE_GROWTH_HORIZON_YEARS,
        mean_block_days=NULL_BOOTSTRAP_MEAN_BLOCK_DAYS,
        seed=EXPOSURE_SCAN_SEED,
    )
    return {
        "run_dir": run_name,
        "strategy_id": artifacts.strategy_id,
        "execution_bound": artifacts.execution_bound,
        "exposure_multiplier": artifacts.exposure_multiplier,
        "grid": list(solution.grid),
        "growth": list(solution.growth),
        "ruin_probability": list(solution.ruin_probability),
        "argmax": solution.argmax,
        "chosen": solution.chosen,
        "gap_events_per_year": solution.gap_events_per_year,
        "gap_sample_size": solution.gap_sample_size,
        "gap_symbols": sorted(gap_symbols),
        "mean_haircut": EXPOSURE_SCAN_MEAN_HAIRCUT,
        "plateau_tolerance": EXPOSURE_SCAN_PLATEAU_TOLERANCE,
        "seed": EXPOSURE_SCAN_SEED,
        "unlever_assumption": "unit returns and max name weight are linear rescalings of the levered ledger; residual drift/cost nonlinearity is accepted",
    }


def run_exposure_scan(request: ExposureScanRequest) -> ExposureScanReport:
    """Re-derive and atomically persist the growth exposure rung beside one finished strategy run.

    Args:
        request: Run directory, optional OHLCV root override and memory budget.
    Returns:
        Final `exposure.json` path and the persisted mapping.
    Raises:
        AccountReplayError: Missing run directory, occupied `exposure.json` (checked before any
            read or panel load), invalid run artifacts, resource rejection, data-integrity or
            solver failure, or write failure. `exposure.json` never exists after a failure.
    """
    from src.core.panel import load_base_panel
    from src.core.resources import _current_tree_swap_bytes, assert_mhs_stage_allocation, resolve_mhs_memory_budget
    from src.evaluation.exposure import structurally_excluded_symbols

    run_dir = request.run_dir
    if not run_dir.is_dir():
        raise AccountReplayError(f"run-dir must be an existing strategy run directory, got {str(run_dir)!r}")
    exposure_path = run_dir / "exposure.json"
    if os.path.lexists(exposure_path):
        raise AccountReplayError(f"exposure output must be fresh: {exposure_path} already exists")
    try:
        artifacts = load_strategy_run_artifacts(run_dir)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise AccountReplayError(f"invalid strategy run artifacts: {exc}") from exc
    root = str(request.data_root) if request.data_root is not None else str(FUTURES_DATA_DIR / "ohlcv")
    try:
        resolved = resolve_mhs_memory_budget(request.memory_budget)
        initial_swap_bytes = _current_tree_swap_bytes()

        def _admit_panel(estimated_bytes: int) -> None:
            assert_mhs_stage_allocation(
                stage="strategy_source_panel", estimated_bytes=int(estimated_bytes),
                budget=resolved, replay=False, initial_swap_bytes=initial_swap_bytes,
            )

        assert_mhs_stage_allocation(
            stage="strategy_source_panel", estimated_bytes=0,
            budget=resolved, replay=False, initial_swap_bytes=initial_swap_bytes,
        )
        panel = load_base_panel(
            root, "1h", ("close", "quote_vol"), artifacts.source_start, artifacts.evaluation_end,
            partition="all", selection_mode="causal_history", allocation_admission=_admit_panel,
        )
        daily_close = panel["close"].resample("1D").last().astype("float64")
        daily_quote_volume = panel["quote_vol"].resample("1D").sum(min_count=1).astype("float64")
        census = tuple(panel["close"].columns)
        excluded = structurally_excluded_symbols() if len(census) else frozenset()
        exposure = derive_growth_exposure(
            artifacts, run_name=run_dir.name, daily_close=daily_close,
            daily_quote_volume=daily_quote_volume, census=census, excluded_symbols=excluded,
        )
        exposure["created_at"] = pd.Timestamp.now(tz="UTC").isoformat()
        tmp_path = run_dir / "exposure.json.tmp"
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(exposure, handle, sort_keys=True)
        os.replace(tmp_path, exposure_path)
    except (DataIntegrityError, ValueError, OSError) as exc:
        raise AccountReplayError(f"exposure scan failed: {exc}") from exc
    return ExposureScanReport(path=exposure_path, payload=exposure)
