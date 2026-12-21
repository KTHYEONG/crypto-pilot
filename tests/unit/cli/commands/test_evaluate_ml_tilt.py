"""evaluate ml-tilt-accept: the C1 evidence triple gates the ML tilt acceptance block (store fixtures only)."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation.holdout import record_holdout_look
from src.strategy.release import releases_dir
from src.strategy.risk_overlays import signal_digest_with_overlay

from src.cli.commands.evaluate_ml_tilt import run_ml_tilt_accept_command
from src.core.params import ACCOUNT_MEAN_HAIRCUT
from src.evaluation.compare import ComparisonCriteria
from src.evaluation.comparison_prereg import ComparisonPrereg, register_comparison
from src.strategy.release import ML_TILT_PREREG_VERDICT_RELPATH, load_release, record_acceptance
from src.strategy.store import EXAMPLE_STORE_ROOT, strategy_values

FIXTURE_STORE = Path(__file__).resolve().parents[3] / "fixtures" / "strategy_store"
MODEL_SHA = "1" * 64
DEFINITION = "d" * 64
ACCOUNT_DIGEST = "f" * 64
EVAL_START = "2025-01-01T00:00:00+00:00"
EVAL_END = "2026-10-01T00:00:00+00:00"


def _growth_policy(haircut: object) -> dict[str, object]:
    from dataclasses import asdict

    from src.strategy.sizing import account_growth_policy

    return {**asdict(account_growth_policy()), "mean_haircut": haircut}


def _write_bootstrap(path: Path, **metadata: str) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    tags = {
        "ml_tilt_digest": ACCOUNT_DIGEST,
        "execution": "maker",
        "strategy_id": "flow_mom_top20",
        "evaluation_start": EVAL_START,
        "evaluation_end": EVAL_END,
        **metadata,
    }
    table = pa.table({"weight": [0.5]}).replace_schema_metadata(tags)
    pq.write_table(table, path)


@pytest.fixture(autouse=True)
def _fresh_store_cache():
    strategy_values.cache_clear()
    yield
    strategy_values.cache_clear()


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    store = tmp_path / "store"
    shutil.copytree(FIXTURE_STORE, store)
    monkeypatch.setenv("CRYPTO_STRATEGY_STORE", str(store))
    strategy_values.cache_clear()
    release = load_release("flow_mom_top20", root=store)
    record_acceptance("flow_mom_top20", spec_digest=release.spec_digest, evaluation_digest="eval-1", root=store)

    verdict = store / ML_TILT_PREREG_VERDICT_RELPATH
    verdict.parent.mkdir(parents=True)
    verdict.write_text(json.dumps({"C1": {"PASS": True}}), encoding="utf-8")

    run = tmp_path / "run-c1"
    run.mkdir()
    account = {
        "strategy_id": "flow_mom_top20",
        "capital": 300.0,
        "execution": {"mode": "maker"},
        "policy": _growth_policy(ACCOUNT_MEAN_HAIRCUT),
        "liquidated_at": None,
        "stress_execution": {"liquidated_at": None},
        "initial_margin_breaches": 0,
        "ml_tilt_digest": ACCOUNT_DIGEST,
        "signal_digest": ACCOUNT_DIGEST,
        "definition_digest": DEFINITION,
        "evaluation_start": EVAL_START,
        "evaluation_end": EVAL_END,
    }
    (run / "account.json").write_text(json.dumps(account), encoding="utf-8")
    bootstrap = tmp_path / "unit.parquet"
    _write_bootstrap(bootstrap)

    import src.strategy.release as release_module

    manifest = {
        "ml_tilt_digest": ACCOUNT_DIGEST,
        "ml_tilt_definition": DEFINITION,
        "ml_tilt_models": [["2026-10-01T00:00:00+00:00", MODEL_SHA]],
    }
    monkeypatch.setattr(release_module, "ml_tilt_manifest", lambda _models: manifest)
    return {"store": store, "run": run, "bootstrap": bootstrap, "verdict": verdict, "account": account}


def _args(evidence, **overrides) -> argparse.Namespace:
    fields = {
        "account_run": str(evidence["run"]),
        "models": str(evidence["run"].parent / "models"),
        "bootstrap": str(evidence["bootstrap"]),
        "execution_policy": "strict_passive_repeg",
        "write": False,
    }
    fields.update(overrides)
    return argparse.Namespace(**fields)


def _write_account(evidence, mutate) -> None:
    account = dict(evidence["account"])
    mutate(account)
    (evidence["run"] / "account.json").write_text(json.dumps(account), encoding="utf-8")


def test_accept_dry_run_prints_block_and_writes_nothing(evidence, capsys) -> None:
    release_file = evidence["store"] / "crypto-pilot" / "releases" / "flow_mom_top20.json"
    before = release_file.read_bytes()
    run_ml_tilt_accept_command(_args(evidence))
    block = json.loads(capsys.readouterr().out)
    assert block["definition_digest"] == DEFINITION
    assert block["target_capital_usdt"] == 300.0
    assert block["models"] == [["2026-10-01T00:00:00+00:00", MODEL_SHA]]
    assert block["unit_bootstrap_sha256"] == hashlib.sha256(evidence["bootstrap"].read_bytes()).hexdigest()
    assert block["account_run"] == "run-c1"
    assert release_file.read_bytes() == before


def test_accept_write_records_block(evidence) -> None:
    run_ml_tilt_accept_command(_args(evidence, write=True))
    release = load_release("flow_mom_top20", root=evidence["store"])
    acceptance = release.ml_tilt_acceptance
    assert acceptance is not None
    assert acceptance.target_capital_usdt == 300.0
    assert acceptance.account_sha256 == hashlib.sha256((evidence["run"] / "account.json").read_bytes()).hexdigest()
    assert acceptance.prereg_verdict_sha256 == hashlib.sha256(evidence["verdict"].read_bytes()).hexdigest()
    assert acceptance.account_ml_tilt_digest == ACCOUNT_DIGEST


@pytest.mark.parametrize(
    ("mutate", "bootstrap_name", "verdict_pass", "reason"),
    [
        (lambda a: a.update(ml_tilt_digest="0" * 64), "unit.parquet", True, "ml_tilt_digest"),
        (lambda a: a.update(execution={"mode": "taker"}), "unit.parquet", True, "execution mode"),
        (lambda a: a.update(policy={"kind": "fixed"}), "unit.parquet", True, "policy kind"),
        (lambda a: a.update(liquidated_at="2026-10-05T00:00:00+00:00"), "unit.parquet", True, "not liquidated"),
        (lambda a: a.update(initial_margin_breaches=2), "unit.parquet", True, "initial margin"),
        (lambda a: None, "unit.parquet", False, "C1 verdict"),
        (lambda a: None, "unit.parquet.enc", True, "sealed bootstrap"),
    ],
)
def test_accept_refuses_bad_evidence(evidence, mutate, bootstrap_name, verdict_pass, reason) -> None:
    _write_account(evidence, mutate)
    evidence["verdict"].write_text(json.dumps({"C1": {"PASS": verdict_pass}}), encoding="utf-8")
    bootstrap = evidence["bootstrap"].with_name(bootstrap_name)
    if bootstrap_name.endswith(".enc"):
        bootstrap.write_bytes(b"sealed")
    release_file = evidence["store"] / "crypto-pilot" / "releases" / "flow_mom_top20.json"
    before = release_file.read_bytes()
    with pytest.raises(SystemExit, match=reason):
        run_ml_tilt_accept_command(_args(evidence, bootstrap=str(bootstrap), write=True))
    assert release_file.read_bytes() == before
    assert load_release("flow_mom_top20", root=evidence["store"]).ml_tilt_acceptance is None


OVERLAY = "9" * 64
C2_BASE_SIGNAL = "1" * 64
C2_CAND_SIGNAL = signal_digest_with_overlay(ACCOUNT_DIGEST, OVERLAY)
C2_BASE_DEFINITION = C2_BASE_SIGNAL
C2_CAND_DEFINITION = signal_digest_with_overlay(DEFINITION, OVERLAY)
C2_CRITERIA = ComparisonCriteria(
    alpha=0.05, mdd_margin=0.05, min_reference_days=30, min_test_days=30, min_year_days=30, max_losing_years=0,
)
C2_SPLIT = pd.Timestamp("2026-07-01", tz="UTC")
C2_INDEX = pd.date_range(EVAL_START, periods=638, freq="D", tz="UTC")


def _write_run(run_dir: Path, *, signal: str, definition: str, haircut: float, overlay: str | None, seed: int = 0,
               worse: bool = False) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    returns = 0.001 + 0.01 * rng.standard_normal(len(C2_INDEX))
    if worse:
        returns[-169:] -= 0.001
    equity = 300.0 * np.cumprod(1.0 + returns)
    pd.DataFrame({"equity": equity, "exposure": np.ones(len(C2_INDEX))}, index=C2_INDEX).to_parquet(
        run_dir / "account_daily.parquet")
    payload = {
        "capital": 300.0,
        "strategy_id": "flow_mom_top20",
        "signal_digest": signal,
        "definition_digest": definition,
        "risk_overlay_digest": overlay,
        "execution": {"mode": "maker", "maker_fee_bps": 2.0, "taker_fee_bps": 5.0},
        "policy": _growth_policy(haircut),
        "evaluation_start": EVAL_START,
        "evaluation_end": EVAL_END,
        "design_data_cutoff": C2_SPLIT.isoformat(),
        "liquidated_at": None,
        "initial_margin_breaches": 0,
        "stress_execution": {"liquidated_at": None},
        "ml_tilt_digest": ACCOUNT_DIGEST,
    }
    (run_dir / "account.json").write_text(json.dumps(payload), encoding="utf-8")


def _register_c2(evidence, *, allowed=("mean_haircut",), candidate=C2_CAND_DEFINITION, candidate_haircut=0.25,
                 look: bool = True,
                 prefix: tuple[tuple[str, str], ...] = (("2026-10-01T00:00:00+00:00", MODEL_SHA),)) -> Path:
    prereg = ComparisonPrereg(
        name="c2_book",
        strategy_id="flow_mom_top20",
        criteria=C2_CRITERIA,
        baseline_definition_digest=C2_BASE_DEFINITION,
        candidate_definition_digest=candidate,
        allowed_policy_diff=tuple(allowed),
        baseline_policy=dict.fromkeys(allowed, ACCOUNT_MEAN_HAIRCUT),
        candidate_policy=dict.fromkeys(allowed, candidate_haircut),
        candidate_model_prefix=prefix,
        split=C2_SPLIT,
        test_end=pd.Timestamp(EVAL_END),
        registered_at=pd.Timestamp.now(tz="UTC"),
    )
    path = register_comparison(prereg)
    if look:
        record_holdout_look(
            "flow_mom_top20", "s" * 64, (C2_SPLIT, pd.Timestamp(EVAL_END)),
            path=releases_dir() / "flow_mom.holdout.jsonl", signal_digest=C2_CAND_SIGNAL, purpose="account",
            definition_digest=candidate,
        )
    return path


def _c2_candidate(evidence, *, worse: bool = False) -> None:
    _write_run(evidence["run"], signal=C2_CAND_SIGNAL, definition=C2_CAND_DEFINITION, haircut=0.25, overlay=OVERLAY,
               seed=0, worse=worse)
    _write_bootstrap(evidence["bootstrap"], risk_overlay_digest=OVERLAY)


@pytest.fixture
def c2_baseline(evidence, tmp_path) -> Path:
    run = tmp_path / "base-c1"
    _write_run(run, signal=C2_BASE_SIGNAL, definition=C2_BASE_DEFINITION, haircut=ACCOUNT_MEAN_HAIRCUT, overlay=None, seed=0)
    return run


def test_c2_accept_without_comparison_refused(evidence) -> None:
    _c2_candidate(evidence)
    with pytest.raises(SystemExit, match="beyond-C1"):
        run_ml_tilt_accept_command(_args(evidence, write=True))


def test_c2_accept_with_fresh_prereg_pass(evidence, c2_baseline, capsys) -> None:
    _c2_candidate(evidence)
    prereg_path = _register_c2(evidence)
    run_ml_tilt_accept_command(_args(evidence, baseline_run=str(c2_baseline),
                                     comparison_prereg=str(prereg_path), write=True))
    acceptance = load_release("flow_mom_top20", root=evidence["store"]).ml_tilt_acceptance
    assert acceptance is not None
    assert acceptance.risk_overlay_digest == OVERLAY
    assert acceptance.mean_haircut == 0.25
    assert acceptance.comparison_digest is not None
    assert acceptance.comparison_prereg_sha256 == hashlib.sha256(prereg_path.read_bytes()).hexdigest()


def test_c2_accept_with_failing_comparison_refused(evidence, c2_baseline) -> None:
    _c2_candidate(evidence, worse=True)
    prereg_path = _register_c2(evidence)
    with pytest.raises(SystemExit, match="preregistered comparison verdict is fail"):
        run_ml_tilt_accept_command(_args(evidence, baseline_run=str(c2_baseline),
                                         comparison_prereg=str(prereg_path), write=True))
    assert load_release("flow_mom_top20", root=evidence["store"]).ml_tilt_acceptance is None


def test_comparison_args_must_come_together(evidence, c2_baseline) -> None:
    with pytest.raises(SystemExit, match="given together"):
        run_ml_tilt_accept_command(_args(evidence, baseline_run=str(c2_baseline)))


def test_c1_accept_with_fresh_prereg_records_comparison_evidence(evidence, c2_baseline) -> None:
    _write_run(evidence["run"], signal=ACCOUNT_DIGEST, definition=DEFINITION, haircut=ACCOUNT_MEAN_HAIRCUT, overlay=None)
    prereg_path = _register_c2(evidence, candidate=DEFINITION, candidate_haircut=ACCOUNT_MEAN_HAIRCUT)
    run_ml_tilt_accept_command(_args(evidence, baseline_run=str(c2_baseline),
                                     comparison_prereg=str(prereg_path), write=True))
    acceptance = load_release("flow_mom_top20", root=evidence["store"]).ml_tilt_acceptance
    assert acceptance.risk_overlay_digest is None
    assert acceptance.comparison_digest is not None


def test_accept_refuses_example_store(evidence, monkeypatch) -> None:
    monkeypatch.setenv("CRYPTO_STRATEGY_STORE", str(EXAMPLE_STORE_ROOT))
    strategy_values.cache_clear()
    with pytest.raises(SystemExit, match="ml-tilt-accept refused"):
        run_ml_tilt_accept_command(_args(evidence))


def test_accept_second_write_is_refused(evidence) -> None:
    run_ml_tilt_accept_command(_args(evidence, write=True))
    with pytest.raises(SystemExit, match="already recorded"):
        run_ml_tilt_accept_command(_args(evidence, write=True))


def test_accept_refuses_blank_execution_policy(evidence) -> None:
    with pytest.raises(SystemExit, match="execution policy"):
        run_ml_tilt_accept_command(_args(evidence, execution_policy="  "))


def test_accept_refuses_unaccepted_base_release(evidence) -> None:
    release_file = evidence["store"] / "crypto-pilot" / "releases" / "flow_mom_top20.json"
    raw = json.loads(release_file.read_text(encoding="utf-8"))
    raw["verdict"] = None
    release_file.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(SystemExit, match="base release is not accepted"):
        run_ml_tilt_accept_command(_args(evidence))


def test_accept_refuses_stress_liquidation(evidence) -> None:
    _write_account(evidence, lambda a: a.update(stress_execution={"liquidated_at": "2026-10-05T00:00:00+00:00"}))
    with pytest.raises(SystemExit, match="stress not liquidated"):
        run_ml_tilt_accept_command(_args(evidence))


def test_accept_refuses_policy_other_than_accepted(evidence) -> None:
    with pytest.raises(SystemExit, match="execution policy"):
        run_ml_tilt_accept_command(_args(evidence, execution_policy="taker_parity"))


@pytest.mark.parametrize(
    "metadata",
    [
        {"ml_tilt_digest": "0" * 64},
        {"execution": "taker"},
        {"strategy_id": "flow_mom_top40_control"},
        {"evaluation_start": "2024-01-01T00:00:00+00:00"},
        {"evaluation_end": "2026-11-01T00:00:00+00:00"},
    ],
)
def test_accept_refuses_bootstrap_from_other_digest_or_window(evidence, metadata) -> None:
    _write_bootstrap(evidence["bootstrap"], **metadata)
    with pytest.raises(SystemExit, match="bootstrap provenance"):
        run_ml_tilt_accept_command(_args(evidence))


def test_accept_refuses_bootstrap_without_parquet_metadata(evidence) -> None:
    evidence["bootstrap"].write_bytes(b"not a parquet file")
    with pytest.raises(SystemExit, match="bootstrap provenance"):
        run_ml_tilt_accept_command(_args(evidence))


def test_accept_refuses_unbound_signal_digest(evidence) -> None:
    _write_account(evidence, lambda a: a.update(signal_digest="e" * 64))
    with pytest.raises(SystemExit, match="does not bind"):
        run_ml_tilt_accept_command(_args(evidence))


def test_accept_refuses_non_numeric_haircut(evidence) -> None:
    _write_account(evidence, lambda a: a.update(policy=_growth_policy("0.5")))
    with pytest.raises(SystemExit, match="mean_haircut must be a finite number"):
        run_ml_tilt_accept_command(_args(evidence))


def test_accept_refuses_bootstrap_without_overlay_provenance(evidence, c2_baseline) -> None:
    _c2_candidate(evidence)
    _write_bootstrap(evidence["bootstrap"])
    prereg_path = _register_c2(evidence)
    with pytest.raises(SystemExit, match="bootstrap provenance"):
        run_ml_tilt_accept_command(_args(evidence, baseline_run=str(c2_baseline), comparison_prereg=str(prereg_path)))


def test_accept_refuses_prereg_split_inside_design_data(evidence, c2_baseline) -> None:
    _c2_candidate(evidence)
    for run in (evidence["run"], c2_baseline):
        payload = json.loads((run / "account.json").read_text(encoding="utf-8"))
        payload["design_data_cutoff"] = (C2_SPLIT + pd.Timedelta(days=30)).isoformat()
        (run / "account.json").write_text(json.dumps(payload), encoding="utf-8")
    prereg_path = _register_c2(evidence)
    with pytest.raises(SystemExit, match="design cutoff"):
        run_ml_tilt_accept_command(_args(evidence, baseline_run=str(c2_baseline), comparison_prereg=str(prereg_path)))


def test_accept_refuses_account_changed_mid_acceptance(evidence, c2_baseline, monkeypatch) -> None:
    import dataclasses

    import src.evaluation.compare as compare_mod

    _c2_candidate(evidence)
    prereg_path = _register_c2(evidence)
    real = compare_mod.load_account_run

    def _swapped(path):
        run = real(path)
        return dataclasses.replace(run, account_sha256="0" * 64) if Path(path) == evidence["run"] else run

    monkeypatch.setattr(compare_mod, "load_account_run", _swapped)
    with pytest.raises(SystemExit, match="changed during acceptance"):
        run_ml_tilt_accept_command(_args(evidence, baseline_run=str(c2_baseline), comparison_prereg=str(prereg_path)))


def test_accept_refuses_prereg_without_post_registration_look(evidence, c2_baseline) -> None:
    _c2_candidate(evidence)
    prereg_path = _register_c2(evidence, look=False)
    with pytest.raises(SystemExit, match="no journaled candidate look"):
        run_ml_tilt_accept_command(_args(evidence, baseline_run=str(c2_baseline), comparison_prereg=str(prereg_path)))


def test_accept_refuses_prereg_not_pinning_haircut(evidence, c2_baseline) -> None:
    _write_run(evidence["run"], signal=ACCOUNT_DIGEST, definition=DEFINITION, haircut=ACCOUNT_MEAN_HAIRCUT, overlay=None)
    prereg_path = _register_c2(evidence, allowed=(), candidate=DEFINITION)
    with pytest.raises(SystemExit, match="must pin mean_haircut"):
        run_ml_tilt_accept_command(_args(evidence, baseline_run=str(c2_baseline), comparison_prereg=str(prereg_path)))


def test_accept_refuses_bootstrap_swapped_mid_acceptance(evidence, monkeypatch) -> None:
    import src.cli.commands.evaluate_ml_tilt as evaluate_ml_mod

    real = evaluate_ml_mod._sha256_file
    calls: list[Path] = []

    def _drifting(path: Path) -> str:
        calls.append(Path(path))
        digest = real(path)
        return "0" * 64 if Path(path) == evidence["bootstrap"] and calls.count(Path(path)) > 1 else digest

    monkeypatch.setattr(evaluate_ml_mod, "_sha256_file", _drifting)
    with pytest.raises(SystemExit, match="bootstrap changed during acceptance"):
        run_ml_tilt_accept_command(_args(evidence))


def test_accept_refuses_policy_drift_beyond_haircut(evidence) -> None:
    _write_account(evidence, lambda a: a.update(policy={**_growth_policy(ACCOUNT_MEAN_HAIRCUT), "impact_y": 0.0}))
    with pytest.raises(SystemExit, match="differs from the live growth policy"):
        run_ml_tilt_accept_command(_args(evidence))


def test_accept_refuses_window_seen_by_another_signal_first(evidence, c2_baseline) -> None:
    _c2_candidate(evidence)
    record_holdout_look(
        "flow_mom_top20", "s" * 64, (C2_SPLIT, pd.Timestamp(EVAL_END)),
        path=releases_dir() / "flow_mom.holdout.jsonl", signal_digest=C2_BASE_SIGNAL, purpose="account",
        definition_digest=C2_BASE_DEFINITION,
    )
    prereg_path = _register_c2(evidence)
    with pytest.raises(SystemExit, match="another signal observed the test window"):
        run_ml_tilt_accept_command(_args(evidence, baseline_run=str(c2_baseline), comparison_prereg=str(prereg_path)))


def test_accept_refuses_definition_mismatch(evidence) -> None:
    _write_account(evidence, lambda a: a.update(definition_digest="e" * 64))
    with pytest.raises(SystemExit, match="definition digest does not match"):
        run_ml_tilt_accept_command(_args(evidence))


@pytest.mark.parametrize("prefix", [(), (("2026-10-01T00:00:00+00:00", "e" * 64),)])
def test_accept_refuses_models_not_keeping_registered_prefix(evidence, c2_baseline, prefix) -> None:
    _c2_candidate(evidence)
    prereg_path = _register_c2(evidence, prefix=prefix)
    with pytest.raises(SystemExit, match="models pinned at registration"):
        run_ml_tilt_accept_command(_args(evidence, baseline_run=str(c2_baseline), comparison_prereg=str(prereg_path)))
