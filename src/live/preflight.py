"""Preflight gate: GET-only, zero side-effects checks before live execution."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from src.common.errors import DataIntegrityError
from src.live.settings import ExecutionMode

if TYPE_CHECKING:
    from src.live.settings import LiveSettings

logger = logging.getLogger("LivePreflight")


@dataclass(frozen=True, slots=True)
class PreflightCheck:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True, slots=True)
class PreflightReport:
    checks: tuple[PreflightCheck, ...]

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)


def _load_artifact_frame(artifact_path: Path, artifact_key: Any | None) -> pd.DataFrame:
    if artifact_path.suffix == ".enc":
        if artifact_key is None:
            from src.live.errors import ArtifactSealError

            raise ArtifactSealError(f"sealed artifact requires a key: {artifact_path}")
        from src.live.crypto import derive_key, read_sealed_parquet

        key = derive_key(artifact_key)
        return read_sealed_parquet(artifact_path, key)
    try:
        frame = pd.read_parquet(artifact_path)
    except (FileNotFoundError, OSError) as exc:
        raise DataIntegrityError(f"target weights artifact missing: {artifact_path}") from exc
    return frame


def tax_collection_check(settings: LiveSettings, tax_dir: Path) -> PreflightCheck:
    """Whether venue tax collection is configured safely for this mode (no I/O, no logging).

    A live account traded without collection loses venue history the yearly tax summary needs
    (income retention ~3 months, trades ~6 months), and the loss is only discovered at filing
    time. Mainnet therefore fails closed; testnet only warns because its history has no tax
    consequence; suppressed modes write simulated records and are not applicable.
    """
    if settings.mode.suppresses_mutations:
        return PreflightCheck(name="tax_collection_ready", passed=True, detail="suppressed mode: simulated tax records")
    if settings.tax_collection_enabled:
        return PreflightCheck(name="tax_collection_ready", passed=True, detail=f"enabled=True tax_dir={tax_dir}")
    if settings.mode is ExecutionMode.LIVE_MAINNET:
        return PreflightCheck(
            name="tax_collection_ready", passed=False,
            detail=f"[RISK] live_mainnet requires LIVE_TAX_COLLECTION_ENABLED=true tax_dir={tax_dir}",
        )
    return PreflightCheck(
        name="tax_collection_ready", passed=True,
        detail=f"WARNING: venue tax collection disabled on live_testnet tax_dir={tax_dir}",
    )


def strategy_store_check() -> PreflightCheck:
    """Fail closed unless the private strategy store loads and is not the public example (no values in detail)."""
    from src.strategy.store import strategy_values

    try:
        values = strategy_values()
    except Exception as exc:
        return PreflightCheck(name="strategy_store", passed=False, detail=f"[RISK] strategy store unusable: {exc}")
    if values.example:
        return PreflightCheck(
            name="strategy_store", passed=False,
            detail="[RISK] public example strategy store is active; set CRYPTO_STRATEGY_STORE",
        )
    return PreflightCheck(name="strategy_store", passed=True, detail=f"revision={values.revision or 'none'}")


def release_gate_check(settings: Any, *, root: Path | None = None) -> PreflightCheck:
    """Real-money start gate: LIVE_MAINNET needs an ACCEPTed release matching the daemon book.

    SHADOW/PAPER/LIVE_TESTNET pass unconditionally (detail line only) — paper mode is an
    operational check and is never gated or evaluated.
    """
    mode = getattr(settings, "mode", None)
    if mode is not ExecutionMode.LIVE_MAINNET:
        return PreflightCheck(
            name="release_gate",
            passed=True,
            detail="suppressed mode: paper mode is an operational check and is never gated",
        )
    if getattr(settings, "ml_tilt_model_dir", None) is not None:
        return _ml_tilt_release_gate(settings, root)
    try:
        from src.core.params import ACCOUNT_EXPOSURE_CAP
        from src.live.runner import _unit_bootstrap_sha256
        from src.strategy.release import effective_spec_digest, load_release, strategy_spec_digest
        from src.strategy.store import strategy_values
        from src.strategy.targets import FLOW_MOM_TOP20

        release = load_release(FLOW_MOM_TOP20.strategy_id, root=root)
        if release.verdict != "accept":
            return PreflightCheck(
                name="release_gate", passed=False,
                detail=f"[RISK] strategy {release.strategy_id} has no ACCEPT verdict (verdict={release.verdict})",
            )
        if getattr(settings, "vol_aware_clip_ref", None) is not None or getattr(settings, "kelly_mean_haircut", None) is not None:
            return PreflightCheck(
                name="release_gate", passed=False,
                detail="[RISK] risk overlay or kelly haircut needs an ML tilt acceptance that binds it",
            )
        bootstrap_digest = _unit_bootstrap_sha256(settings)
        if bootstrap_digest is None or release.evaluation_digest is None:
            raise DataIntegrityError("accepted release requires evaluation and unit-bootstrap digests")
        sizing = {"name_clip": strategy_values().name_clip, "execution_policy": settings.execution_policy,
                  "unit_bootstrap_sha256": bootstrap_digest, "exposure_cap": ACCOUNT_EXPOSURE_CAP}
        expected = strategy_spec_digest(FLOW_MOM_TOP20, sizing)
        if settings.notional_equity_usdt != release.target_capital_usdt:
            raise DataIntegrityError("daemon capital differs from evaluated capital")
        if str(release.sizing.get("execution_policy", "")) != str(getattr(settings, "execution_policy", "")):
            return PreflightCheck(name="release_gate", passed=False,
                                  detail="[RISK] daemon execution policy differs from the accepted release")
        effective = effective_spec_digest(release)
        if effective != expected:
            return PreflightCheck(
                name="release_gate", passed=False,
                detail=f"[RISK] running book digest differs from the accepted release (effective={effective[:12]})",
            )
        return PreflightCheck(
            name="release_gate", passed=True,
            detail=f"release {release.strategy_id} verdict=accept digest={effective[:12]}",
        )
    except Exception as exc:
        return PreflightCheck(name="release_gate", passed=False, detail=f"[RISK] release gate failed closed: {exc}")


def _ml_tilt_mismatch(settings: Any, acceptance: Any, manifest: dict[str, Any]) -> str | None:
    from src.live.runner import _unit_bootstrap_sha256, live_risk_overlay_digest
    from src.strategy.release import ml_tilt_models_cover
    from src.strategy.sizing import account_growth_policy

    if manifest["ml_tilt_definition"] != acceptance.definition_digest:
        return "[RISK] ml tilt definition differs from the accepted release"
    if not ml_tilt_models_cover(acceptance.models, manifest["ml_tilt_models"]):
        return "[RISK] ml tilt models differ from the accepted set"
    if _unit_bootstrap_sha256(settings) != acceptance.unit_bootstrap_sha256:
        return "[RISK] unit bootstrap differs from the accepted release"
    if float(settings.notional_equity_usdt) != acceptance.target_capital_usdt:
        return "[RISK] daemon capital differs from the accepted capital"
    if str(settings.execution_policy) != acceptance.execution_policy:
        return "[RISK] daemon execution policy differs from the accepted release"
    if live_risk_overlay_digest(settings) != acceptance.risk_overlay_digest:
        return "[RISK] risk overlay differs from the accepted release"
    live_haircut = (
        settings.kelly_mean_haircut if settings.kelly_mean_haircut is not None
        else account_growth_policy().mean_haircut
    )
    if live_haircut != acceptance.mean_haircut:
        return "[RISK] kelly mean haircut differs from the accepted release"
    return None


def _ml_tilt_release_gate(settings: Any, root: Path | None) -> PreflightCheck:
    """Mainnet ML tilt gate: the base book is accepted and a human-merged ML acceptance matches the daemon."""
    from src.core.params import ACCOUNT_EXPOSURE_CAP
    from src.live.strategy_book import live_ml_tilt_manifest
    from src.strategy.release import effective_spec_digest, load_release, strategy_spec_digest
    from src.strategy.store import strategy_values
    from src.strategy.targets import FLOW_MOM_TOP20

    def fail(detail: str) -> PreflightCheck:
        return PreflightCheck(name="release_gate", passed=False, detail=detail)

    try:
        release = load_release(FLOW_MOM_TOP20.strategy_id, root=root)
        if release.verdict != "accept":
            return fail(f"[RISK] strategy {release.strategy_id} has no ACCEPT verdict (verdict={release.verdict})")
        sizing = {"name_clip": strategy_values().name_clip, "execution_policy": release.sizing["execution_policy"],
                  "unit_bootstrap_sha256": release.sizing["unit_bootstrap_sha256"], "exposure_cap": ACCOUNT_EXPOSURE_CAP}
        if effective_spec_digest(release) != strategy_spec_digest(FLOW_MOM_TOP20, sizing):
            return fail("[RISK] running book digest differs from the accepted release")
        acceptance = release.ml_tilt_acceptance
        if acceptance is None:
            return fail("[RISK] ml tilt has no accepted release")
        manifest = live_ml_tilt_manifest(Path(settings.ml_tilt_model_dir))
        mismatch = _ml_tilt_mismatch(settings, acceptance, manifest)
        if mismatch is not None:
            return fail(mismatch)
        return PreflightCheck(
            name="release_gate", passed=True,
            detail=(f"release {release.strategy_id} ml_tilt accepted definition={acceptance.definition_digest[:12]} "
                    f"models={len(acceptance.models)}/{len(manifest['ml_tilt_models'])}"),
        )
    except Exception as exc:
        return fail(f"[RISK] release gate failed closed: {exc}")


def _append_tax_collection_check(settings: Any, checks: list[PreflightCheck]) -> None:
    from src.live.tax_ledger import resolve_tax_ledger_dir

    tax_check = tax_collection_check(settings, resolve_tax_ledger_dir(settings))
    if tax_check.detail.startswith("WARNING:"):
        logger.warning("[RISK] preflight %s", tax_check.detail)
    checks.append(tax_check)


def _append_strategy_store_check(checks: list[PreflightCheck]) -> None:
    store = strategy_store_check()
    if not store.passed:
        logger.critical("[RISK] preflight %s", store.detail)
    checks.append(store)


def _append_release_gate_check(settings: Any, checks: list[PreflightCheck]) -> None:
    gate = release_gate_check(settings)
    if not gate.passed:
        logger.critical("[RISK] preflight %s", gate.detail)
    checks.append(gate)


def run_preflight(
    settings: Any,
    artifact_path: Path,
    *,
    now: pd.Timestamp | None = None,
    market_client: Any | None = None,
    order_client: Any | None = None,
) -> PreflightReport:
    """GET-only, zero side effects. Never aborts on first failure."""
    now_ts = now if now is not None else pd.Timestamp.now(tz="UTC")
    try:
        now_ts_utc = pd.Timestamp(now_ts)
        now_ts_utc = now_ts_utc.tz_localize("UTC") if now_ts_utc.tzinfo is None else now_ts_utc.tz_convert("UTC")
    except Exception:
        now_ts_utc = pd.Timestamp.now(tz="UTC")
    expected = now_ts_utc.normalize()

    checks: list[PreflightCheck] = []

    # --- artifact_readable ---
    frame: pd.DataFrame | None = None
    try:
        frame = _load_artifact_frame(Path(artifact_path), settings.artifact_key)
        idx = pd.DatetimeIndex(frame.index)
        if idx.tz is None:
            raise DataIntegrityError("target weights index must be tz-aware UTC")
        checks.append(PreflightCheck(name="artifact_readable", passed=True, detail=f"rows={len(frame)}"))
    except Exception as exc:
        checks.append(PreflightCheck(name="artifact_readable", passed=False, detail=str(exc)))
        frame = None

    # --- artifact_covers_decision_time ---
    try:
        idx_frame = frame
        if idx_frame is None:
            idx_frame = _load_artifact_frame(Path(artifact_path), settings.artifact_key)
        idx2 = pd.DatetimeIndex(idx_frame.index)
        if idx2.tz is None:
            raise DataIntegrityError("target weights index must be tz-aware UTC")
        if len(idx2) == 0:
            raise DataIntegrityError("target weights artifact is empty")
        latest = idx2.max()
        if expected in idx2:
            passed = True
            staleness = 0.0
        else:
            passed = False
            try:
                staleness = (expected - latest).total_seconds() / 3600.0
            except Exception:
                staleness = float("nan")
        detail = f"expected={expected} latest={latest} staleness_hours={float(staleness):.1f}"
        checks.append(PreflightCheck(name="artifact_covers_decision_time", passed=passed, detail=detail))
    except Exception as exc:
        # If artifact_covers fails due to read error, still ensure detail contains staleness? But we can't.
        # Provide exception text; tests for missing artifact expect this check to be False.
        # Ensure detail at least contains exception.
        checks.append(PreflightCheck(name="artifact_covers_decision_time", passed=False, detail=str(exc)))

    # Resolve market/order clients lazily (default to runner clients) ---
    # We need to avoid creating clients if already injected, to keep GET count bounded.
    # For venue checks we reuse a single exchange payload.

    exchange_payload: Any | None = None
    exchange_detail: str = ""
    # --- venue_exchange_info ---
    try:
        m_client = market_client
        if m_client is None:
            from src.live.runner import _market_client as _runner_market_client

            m_client = _runner_market_client(settings, expected)
        # keep reference for later reuse
        market_client = m_client
        exchange_payload = m_client.exchange_info()
        if not isinstance(exchange_payload, dict):
            raise DataIntegrityError("exchangeInfo returned unexpected schema")
        checks.append(PreflightCheck(name="venue_exchange_info", passed=True, detail="ok"))
        exchange_detail = "ok"
    except Exception as exc:
        checks.append(PreflightCheck(name="venue_exchange_info", passed=False, detail=str(exc)))
        exchange_detail = str(exc)
        exchange_payload = None

    # --- venue_rate_limits ---
    try:
        if exchange_payload is None:
            # No extra GET to keep at most 3 requests; reuse failure reason
            raise DataIntegrityError(f"missing exchange payload: {exchange_detail}")
        from src.live.rest import parse_rate_limits

        parse_rate_limits(exchange_payload)
        checks.append(PreflightCheck(name="venue_rate_limits", passed=True, detail="ok"))
    except Exception as exc:
        checks.append(PreflightCheck(name="venue_rate_limits", passed=False, detail=str(exc)))

    # --- account_configuration ---
    snapshot: Any | None = None
    try:
        from src.live.account import assert_venue_configuration, synthetic_flat_snapshot
        from src.live.runner import NullOrderClient

        o_client = order_client
        if o_client is None:
            from src.live.runner import _order_client as _runner_order_client

            o_client = _runner_order_client(settings, expected)
        order_client = o_client
        if isinstance(o_client, NullOrderClient):
            snapshot = synthetic_flat_snapshot(now_ts_utc)
            assert_venue_configuration(snapshot)
            checks.append(PreflightCheck(name="account_configuration", passed=True, detail="synthetic (paper, no credentials)"))
        else:
            from src.live.account import fetch_account_snapshot

            snapshot = fetch_account_snapshot(o_client, now=now_ts_utc)
            assert_venue_configuration(snapshot)
            checks.append(PreflightCheck(name="account_configuration", passed=True, detail="ok"))
    except Exception as exc:
        checks.append(PreflightCheck(name="account_configuration", passed=False, detail=str(exc)))
        snapshot = None

    # --- position_reconciliation ---
    try:
        if snapshot is None:
            raise DataIntegrityError("missing snapshot: cannot reconcile")
        from src.live.account import RECONCILE_QTY_TOLERANCE_FRACTION, assert_suppressed_venue_flat, reconcile_or_halt
        from src.live.ledger import default_ledger_path, load_ledger

        ledger_path = settings.resolved_ledger_path(default_ledger_path)
        ledger_state = load_ledger(ledger_path)
        ledger_positions = ledger_state.positions
        if settings.mode.suppresses_mutations:
            assert_suppressed_venue_flat(snapshot)
        else:
            reconcile_or_halt(snapshot, ledger_positions, qty_tolerance_fraction=RECONCILE_QTY_TOLERANCE_FRACTION)
        checks.append(PreflightCheck(name="position_reconciliation", passed=True, detail="ok"))
    except Exception as exc:
        checks.append(PreflightCheck(name="position_reconciliation", passed=False, detail=str(exc)))

    # --- venue_leverage_plan (GET-only: 같은 플래너로 계획을 보고만 한다) ---
    try:
        if snapshot is None:
            raise DataIntegrityError("missing snapshot: cannot plan venue leverage")
        if settings.mode.suppresses_mutations:
            checks.append(
                PreflightCheck(
                    name="venue_leverage_plan",
                    passed=True,
                    detail="suppressed mode: venue leverage untouched",
                )
            )
        else:
            if frame is None:
                raise DataIntegrityError("missing artifact: cannot plan venue leverage")
            from src.live.account import parse_leverage_brackets, parse_position_config, plan_venue_leverage

            latest = frame.sort_index().iloc[-1]
            symbols = sorted(str(s) for s, w in latest.items() if pd.notna(w) and float(w) != 0.0)
            plan_client: Any = order_client
            brackets = parse_leverage_brackets(
                plan_client.request("GET", "/fapi/v1/leverageBracket", signed=True)
            )
            configs = parse_position_config(
                plan_client.request("GET", "/fapi/v2/positionRisk", signed=True)
            )
            plan = plan_venue_leverage(
                symbols,
                brackets,
                configs,
                max_gross_leverage=settings.max_gross_leverage,
                buffer_fraction=settings.leverage_buffer_fraction,
            )
            checks.append(
                PreflightCheck(
                    name="venue_leverage_plan",
                    passed=True,
                    detail=(
                        f"symbols={len(symbols)} "
                        f"margin_type_changes={len(plan.margin_type_changes)} "
                        f"leverage_changes={len(plan.leverage_changes)}"
                    ),
                )
            )
    except Exception as exc:
        checks.append(PreflightCheck(name="venue_leverage_plan", passed=False, detail=str(exc)))

    _append_tax_collection_check(settings, checks)
    _append_strategy_store_check(checks)
    _append_release_gate_check(settings, checks)
    return PreflightReport(checks=tuple(checks))
