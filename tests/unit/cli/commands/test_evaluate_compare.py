"""Paired comparison, preregistration and definition-digest CLI contracts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.cli.commands.evaluate as evaluate_mod
import src.cli.commands.evaluate_compare as compare_cli


def _write_compare_run(run_dir: Path, n: int = 400, signal_digest: str = "d" * 64) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp("2024-01-01", tz="UTC")
    index = pd.date_range(start, periods=n, freq="D", tz="UTC")
    rng = np.random.default_rng(0)
    equity = 1000.0 * np.cumprod(1.0 + 0.001 + 0.01 * rng.standard_normal(n))
    pd.DataFrame({"equity": equity, "exposure": np.ones(n)}, index=index).to_parquet(run_dir / "account_daily.parquet")
    (run_dir / "account.json").write_text(json.dumps({
        "capital": 1000.0,
        "strategy_id": "flow_mom_top20",
        "signal_digest": signal_digest,
        "definition_digest": signal_digest,
        "execution": {"mode": "maker", "maker_fee_bps": 2.0},
        "policy": {"kind": "growth"},
        "evaluation_start": start.isoformat(),
        "evaluation_end": (start + pd.Timedelta(days=n)).isoformat(),
        "design_data_cutoff": (start + pd.Timedelta(days=300)).isoformat(),
        "liquidated_at": None,
        "initial_margin_breaches": 0,
        "stress_execution": {"liquidated_at": None},
    }), encoding="utf-8")


def test_compare_cli_exit_and_envelope(tmp_path, monkeypatch, capsys) -> None:
    import src.common.paths as paths_mod
    import src.evaluation.compare as compare_mod

    monkeypatch.setattr(paths_mod, "BACKTESTS_DIR", tmp_path / "backtests")
    monkeypatch.setattr(compare_cli, "BACKTESTS_DIR", tmp_path / "backtests")
    monkeypatch.setattr(compare_mod, "REPORT_BOOTSTRAP_PATHS", 200)
    base, cand = tmp_path / "base", tmp_path / "cand"
    _write_compare_run(base)
    _write_compare_run(cand)
    criteria = tmp_path / "criteria.json"
    criteria.write_text(json.dumps({
        "alpha": 0.05, "mdd_margin": 0.05, "min_reference_days": 30,
        "min_test_days": 30, "min_year_days": 30, "max_losing_years": 0,
    }), encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        compare_cli.run_evaluate_compare_command(argparse.Namespace(
            baseline_run=str(base), candidate_run=str(cand), criteria=str(criteria), split=None, test_end=None,
        ))
    envelope_path = next((tmp_path / "backtests" / "evaluation").glob("compare_cand_*.json"))
    envelope = json.loads(envelope_path.read_text(encoding="utf-8"))
    assert exc.value.code == {"pass": 0, "inconclusive": 2, "fail": 3, "invalid": 4}[envelope["verdict"]]
    assert envelope["digest"] in capsys.readouterr().out
    assert envelope["baseline_account_sha256"] == hashlib.sha256((base / "account.json").read_bytes()).hexdigest()
    assert envelope["candidate_account_sha256"] == hashlib.sha256((cand / "account.json").read_bytes()).hexdigest()


def test_compare_leaf_registered_with_required_args() -> None:
    parser = argparse.ArgumentParser()
    evaluate_mod.add_evaluate_commands(parser)
    args = parser.parse_args(["compare", "--baseline-run", "b", "--candidate-run", "c", "--criteria", "k.json"])
    assert args.handler is compare_cli.run_evaluate_compare_command
    assert (args.baseline_run, args.candidate_run, args.criteria, args.split, args.test_end) == ("b", "c", "k.json", None, None)


def _patch_compare(tmp_path: Path, monkeypatch) -> None:
    import src.common.paths as paths_mod
    import src.evaluation.compare as compare_mod

    monkeypatch.setattr(paths_mod, "BACKTESTS_DIR", tmp_path / "backtests")
    monkeypatch.setattr(compare_cli, "BACKTESTS_DIR", tmp_path / "backtests")
    monkeypatch.setattr(compare_mod, "REPORT_BOOTSTRAP_PATHS", 200)


def _register_prereg(tmp_path: Path, monkeypatch, *, candidate_digest: str) -> tuple[Path, str]:
    from src.evaluation.compare import ComparisonCriteria
    from src.evaluation.comparison_prereg import ComparisonPrereg, register_comparison

    store = tmp_path / "store"
    monkeypatch.setenv("CRYPTO_STRATEGY_STORE", str(store))
    prereg = ComparisonPrereg(
        name="sizing_c2",
        strategy_id="flow_mom_top20",
        criteria=ComparisonCriteria(
            alpha=0.05, mdd_margin=0.05, min_reference_days=30, min_test_days=30, min_year_days=30, max_losing_years=0,
        ),
        baseline_definition_digest="1" * 64,
        candidate_definition_digest=candidate_digest,
        allowed_policy_diff=(),
        baseline_policy={},
        candidate_policy={},
        candidate_model_prefix=(),
        split=pd.Timestamp("2024-10-01", tz="UTC"),
        test_end=pd.Timestamp("2024-12-01", tz="UTC"),
        registered_at=pd.Timestamp.now(tz="UTC"),
    )
    return register_comparison(prereg, root=store), prereg.digest


def _compare_args(base: Path, cand: Path, prereg: Path) -> argparse.Namespace:
    return argparse.Namespace(
        baseline_run=str(base), candidate_run=str(cand), criteria=None, prereg=str(prereg),
        split=None, test_end=None, allow_policy_diff=[],
    )


def test_compare_with_prereg_digest_mismatch_refused(tmp_path, monkeypatch) -> None:
    _patch_compare(tmp_path, monkeypatch)
    base, cand = tmp_path / "base", tmp_path / "cand"
    _write_compare_run(base, signal_digest="1" * 64)
    _write_compare_run(cand, signal_digest="2" * 64)
    prereg_path, _ = _register_prereg(tmp_path, monkeypatch, candidate_digest="3" * 64)
    with pytest.raises(SystemExit, match="compare refused"):
        compare_cli.run_evaluate_compare_command(_compare_args(base, cand, prereg_path))
    assert not list((tmp_path / "backtests" / "evaluation").glob("compare_*.json"))


def test_compare_with_prereg_writes_prereg_digest(tmp_path, monkeypatch) -> None:
    _patch_compare(tmp_path, monkeypatch)
    base, cand = tmp_path / "base", tmp_path / "cand"
    _write_compare_run(base, signal_digest="1" * 64)
    _write_compare_run(cand, signal_digest="2" * 64)
    prereg_path, prereg_digest = _register_prereg(tmp_path, monkeypatch, candidate_digest="2" * 64)
    with pytest.raises(SystemExit) as exc:
        compare_cli.run_evaluate_compare_command(_compare_args(base, cand, prereg_path))
    envelope = json.loads(next((tmp_path / "backtests" / "evaluation").glob("compare_cand_*.json")).read_text(encoding="utf-8"))
    assert envelope["prereg_digest"] == prereg_digest
    assert envelope["allowed_policy_diff"] == []
    assert exc.value.code == compare_cli._EXIT_BY_COMPARISON[envelope["verdict"]]


def test_prereg_excludes_criteria_flag() -> None:
    parser = argparse.ArgumentParser()
    evaluate_mod.add_evaluate_commands(parser)
    with pytest.raises(SystemExit):
        parser.parse_args([
            "compare", "--baseline-run", "b", "--candidate-run", "c", "--prereg", "p.json", "--criteria", "k.json",
        ])


def test_compare_with_prereg_rejects_split_override(tmp_path, monkeypatch) -> None:
    _patch_compare(tmp_path, monkeypatch)
    base, cand = tmp_path / "base", tmp_path / "cand"
    _write_compare_run(base, signal_digest="1" * 64)
    _write_compare_run(cand, signal_digest="2" * 64)
    prereg_path, _ = _register_prereg(tmp_path, monkeypatch, candidate_digest="2" * 64)
    args = _compare_args(base, cand, prereg_path)
    args.split = "2024-10-01"
    with pytest.raises(SystemExit, match="excludes"):
        compare_cli.run_evaluate_compare_command(args)


def _compare_register_args(tmp_path: Path, **overrides) -> argparse.Namespace:
    criteria = tmp_path / "criteria.json"
    criteria.write_text(json.dumps({
        "alpha": 0.05, "mdd_margin": 0.05, "min_reference_days": 30,
        "min_test_days": 30, "min_year_days": 30, "max_losing_years": 0,
    }), encoding="utf-8")
    fields = {
        "name": "sizing_c2", "strategy": "flow_mom_top20", "criteria": str(criteria),
        "baseline_digest": "1" * 64, "candidate_digest": "2" * 64, "split": "2024-10-01",
        "test_end": "2024-12-01",
        "allow_policy_diff": ["mean_haircut=0.25"],
        "baseline_policy": ["mean_haircut=0.5"],
    }
    fields.update(overrides)
    return argparse.Namespace(**fields)


def _bypass_store_guard(monkeypatch) -> None:
    # strategy_values() is process-cached and the temp store has no params.toml; the guard itself is covered below.
    import src.strategy.store as store_mod

    monkeypatch.setattr(store_mod, "refuse_example_store", lambda action: None)


def test_compare_register_writes_prereg_in_store(tmp_path, monkeypatch, capsys) -> None:
    from src.evaluation.comparison_prereg import comparison_prereg_path, load_comparison_prereg

    store = tmp_path / "store"
    monkeypatch.setenv("CRYPTO_STRATEGY_STORE", str(store))
    _bypass_store_guard(monkeypatch)
    compare_cli.run_evaluate_compare_register_command(_compare_register_args(tmp_path))
    path = comparison_prereg_path("sizing_c2", root=store)
    loaded = load_comparison_prereg(path)
    assert loaded.split == pd.Timestamp("2024-10-01", tz="UTC")
    assert loaded.allowed_policy_diff == ("mean_haircut",)
    assert dict(loaded.candidate_policy) == {"mean_haircut": 0.25}
    assert f"digest={loaded.digest}" in capsys.readouterr().out


@pytest.mark.parametrize("item", ["mean_haircut", "=0.25", "mean_haircut=not-json"])
def test_compare_register_rejects_malformed_pinned_policy(tmp_path, monkeypatch, item) -> None:
    monkeypatch.setenv("CRYPTO_STRATEGY_STORE", str(tmp_path / "store"))
    _bypass_store_guard(monkeypatch)
    with pytest.raises(SystemExit, match="allow-policy-diff"):
        compare_cli.run_evaluate_compare_register_command(_compare_register_args(tmp_path, allow_policy_diff=[item]))


def test_compare_register_refuses_example_store(tmp_path, monkeypatch) -> None:
    import src.strategy.store as store_mod

    monkeypatch.delenv("CRYPTO_STRATEGY_STORE", raising=False)
    store_mod.strategy_values.cache_clear()
    try:
        with pytest.raises(SystemExit, match="compare-register refused"):
            compare_cli.run_evaluate_compare_register_command(_compare_register_args(tmp_path))
    finally:
        store_mod.strategy_values.cache_clear()


def test_compare_register_rejects_bad_digest(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CRYPTO_STRATEGY_STORE", str(tmp_path / "store"))
    _bypass_store_guard(monkeypatch)
    with pytest.raises(SystemExit, match="compare-register refused"):
        compare_cli.run_evaluate_compare_register_command(_compare_register_args(tmp_path, baseline_digest="xyz"))


def test_compare_with_prereg_rejects_test_end_override(tmp_path, monkeypatch) -> None:
    _patch_compare(tmp_path, monkeypatch)
    base, cand = tmp_path / "base", tmp_path / "cand"
    _write_compare_run(base, signal_digest="1" * 64)
    _write_compare_run(cand, signal_digest="2" * 64)
    prereg_path, _ = _register_prereg(tmp_path, monkeypatch, candidate_digest="2" * 64)
    args = _compare_args(base, cand, prereg_path)
    args.test_end = "2024-11-01"
    with pytest.raises(SystemExit, match="omit --test-end"):
        compare_cli.run_evaluate_compare_command(args)


def test_definition_digest_cli_prints_helper_value(capsys) -> None:
    from src.cli.commands.backtest import _definition_digest, _vol_aware_clip_config
    from src.strategy.targets import FLOW_MOM_TOP20_ACCOUNT_UNIT

    parser = argparse.ArgumentParser()
    evaluate_mod.add_evaluate_commands(parser)
    args = parser.parse_args(["definition-digest", "--vol-aware-clip-ref", "0.5"])
    args.handler(args)
    printed = capsys.readouterr().out.strip()
    expected = _definition_digest(
        FLOW_MOM_TOP20_ACCOUNT_UNIT, ml_tilt=False, clip=_vol_aware_clip_config(args),
    )
    assert printed == expected
    assert printed != _definition_digest(FLOW_MOM_TOP20_ACCOUNT_UNIT, ml_tilt=False, clip=None)


def test_definition_digest_cli_refuses_without_ml_store_section(monkeypatch) -> None:
    import src.engine.strategy_backtest as run_mod

    monkeypatch.setattr(run_mod, "ml_tilt_values", lambda *a, **k: None)
    parser = argparse.ArgumentParser()
    evaluate_mod.add_evaluate_commands(parser)
    args = parser.parse_args(["definition-digest", "--ml-tilt"])
    with pytest.raises(SystemExit, match="definition-digest refused"):
        args.handler(args)


def test_definition_digest_cli_refuses_invalid_clip_ref() -> None:
    parser = argparse.ArgumentParser()
    evaluate_mod.add_evaluate_commands(parser)
    args = parser.parse_args(["definition-digest", "--vol-aware-clip-ref", "0"])
    with pytest.raises(SystemExit, match="definition-digest refused"):
        args.handler(args)


def test_compare_register_pins_candidate_model_prefix(tmp_path, monkeypatch, capsys) -> None:
    import src.strategy.release as release_mod
    from src.evaluation.comparison_prereg import comparison_prereg_path, load_comparison_prereg

    store = tmp_path / "store"
    monkeypatch.setenv("CRYPTO_STRATEGY_STORE", str(store))
    _bypass_store_guard(monkeypatch)
    sha = "c" * 64
    monkeypatch.setattr(release_mod, "ml_tilt_manifest", lambda _d: {"ml_tilt_models": [["2026-09-25T00:00:00+00:00", sha]]})
    compare_cli.run_evaluate_compare_register_command(
        _compare_register_args(tmp_path, candidate_ml_tilt_models=tmp_path / "models"),
    )
    loaded = load_comparison_prereg(comparison_prereg_path("sizing_c2", root=store))
    assert loaded.candidate_model_prefix == (("2026-09-25T00:00:00+00:00", sha),)
