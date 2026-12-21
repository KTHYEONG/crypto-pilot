"""Paired comparison, preregistration and definition-digest leaves of the evaluate CLI."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from src.common.errors import DataIntegrityError
from src.common.paths import BACKTESTS_DIR

logger = logging.getLogger("EvaluateCli")

_EXIT_BY_COMPARISON = {"pass": 0, "inconclusive": 2, "fail": 3, "invalid": 4}


def add_compare_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the compare, compare-register and definition-digest leaves on the evaluate group."""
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
