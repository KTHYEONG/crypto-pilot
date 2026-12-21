"""C1 ML tilt acceptance leaf of the evaluate CLI: binds the replay, verdict and comparison to the release."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from src.strategy.targets import FLOW_MOM_TOP20

logger = logging.getLogger("EvaluateCli")


def add_ml_tilt_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the ml-tilt-accept leaf on the evaluate group."""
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
    comparison_digest, comparison_prereg_sha = _bind_comparison(
        account_run, account_sha256, manifest, release.design_data_cutoff, baseline_arg, prereg_arg,
    )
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





def _bind_comparison(account_run: Path, account_sha256: str, manifest: dict[str, Any],
                     release_design_cutoff: pd.Timestamp, baseline_arg: str | None,
                     prereg_arg: str | None) -> tuple[str | None, str | None]:
    """Return the (comparison digest, prereg sha256) of a PASS preregistered comparison, or (None, None) when not given."""
    from src.evaluation.compare import ComparisonVerdict, load_account_run  # noqa: PLC0415
    from src.evaluation.comparison_prereg import compare_with_prereg  # noqa: PLC0415

    if baseline_arg is None or prereg_arg is None:
        return None, None
    baseline = load_account_run(Path(baseline_arg))
    candidate = load_account_run(account_run)
    if candidate.account_sha256 != account_sha256:
        raise SystemExit("ml-tilt-accept refused: account run changed during acceptance")
    prereg, comparison = compare_with_prereg(
        Path(prereg_arg), baseline, candidate, require_post_registration_look=True,
    )
    if prereg.split < max(candidate.design_data_cutoff, release_design_cutoff):
        raise SystemExit("ml-tilt-accept refused: preregistered test window must start at or after the design cutoff")
    prefix = [list(item) for item in prereg.candidate_model_prefix]
    if not prefix or [list(map(str, m)) for m in manifest["ml_tilt_models"][: len(prefix)]] != prefix:
        raise SystemExit("ml-tilt-accept refused: model set does not keep the models pinned at registration")
    if "mean_haircut" not in prereg.allowed_policy_diff:
        raise SystemExit("ml-tilt-accept refused: comparison prereg must pin mean_haircut for both runs")
    if comparison.verdict != ComparisonVerdict.PASS:
        raise SystemExit(f"ml-tilt-accept refused: preregistered comparison verdict is {comparison.verdict}")
    return comparison.digest, _sha256_file(Path(prereg_arg))
