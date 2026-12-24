"""SCENARIO_MHS_PERF_P4_01_DEPENDENCY_DIRECTION: module boundary contract."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from pathlib import Path

STAGES_DIR = Path("src/lab/mhs/pipeline/stages")
SCHEMA = Path("src/lab/mhs/report/schema.py")
ARTIFACTS = Path("src/lab/mhs/report/artifacts.py")


def _assert_frozen_entries_live(
    frozen: Mapping[str, int], measured: Mapping[str, int], default_budget: int, label: str
) -> None:
    """Fail when a frozen budget exemption no longer exempts anything.

    Each frozen key must still be present in ``measured`` and its measured size
    must still exceed ``default_budget``; otherwise the exemption is dead weight
    that would silently re-admit growth up to a stale ceiling. ``label`` names
    the budget in the assertion message.
    """
    stale = sorted(
        key
        for key in frozen
        if key not in measured or measured[key] <= default_budget
    )
    assert stale == [], f"stale frozen entries in {label} (shrink or delete): {stale}"


def test_schema_imports_jsonable_from_artifacts_not_evaluation() -> None:
    """schema.py -> report.artifacts._jsonable directly (no evaluation detour)."""
    schema_tree = ast.parse(SCHEMA.read_text(encoding="utf-8"))
    evaluation_jsonable = [
        node.lineno
        for node in ast.walk(schema_tree)
        if isinstance(node, ast.ImportFrom)
        and node.module == "src.lab.mhs.evaluation"
        and any(alias.name == "_jsonable" for alias in node.names)
    ]
    artifacts_jsonable = [
        node.lineno
        for node in ast.walk(schema_tree)
        if isinstance(node, ast.ImportFrom)
        and node.module == "src.lab.mhs.report.artifacts"
        and any(alias.name == "_jsonable" for alias in node.names)
    ]
    assert evaluation_jsonable == []
    assert artifacts_jsonable, "schema must import _jsonable from report.artifacts"
    artifact_tree = ast.parse(ARTIFACTS.read_text(encoding="utf-8"))
    assert any(
        isinstance(node, ast.FunctionDef) and node.name == "_jsonable"
        for node in artifact_tree.body
    )


def test_execution_public_import_surface_stable() -> None:
    """Every public name historically importable from src.engine.execution still is."""
    import importlib

    module = importlib.import_module("src.engine.execution")
    expected_public = (
        "ExecutionDataGap",
        "ExecutionReplayWindow",
        "ExecutionSpec",
        "ForwardExecutionObservation",
        "IsolatedBoundFailure",
        "SimulatedInventoryLedgerResult",
        "StrategyExecutionReplayResult",
        "BatchReplayOutcome",
        "bar_funding_panel",
        "laddered_fill_schedule",
        "mhs_ledger_pnl",
        "mhs_ledger_pnl_multi_tier",
        "notional_weighted_shortfall_bps",
        "passive_fill_shortfall_bps",
        "replay_execution_window_batch",
        "replay_execution_window_batch_isolated",
        "replay_execution_window_pair",
        "replay_execution_windows",
        "replay_execution_windows_coupled",
        "ruin_guard_equity",
        "simulated_inventory_ledger",
        "strategy_aware_execution_replay",
    )
    missing = [name for name in expected_public if not hasattr(module, name)]
    assert missing == []


def test_file_size_budget() -> None:
    """SCENARIO_MHS_PERF_P4_02_TEST_FILE_SIZE_BUDGET: no file under ``tests/``
    exceeds 60 KB, so an AI changing one behavior never has to read a
    hundreds-of-KB test module for unrelated context."""
    budget_bytes = 60 * 1024
    # frozen at measured size; growth fails, shrink requires deleting/lowering the entry.
    frozen_oversized = {
        "tests/unit/live/test_scheduler.py": 171952,  # spec 17 gate tests; ML tilt manifest cases (staged boundary alerts moved to test_ml_tilt_alerts.py); IP-ban aware backoff cases; release-latency buffer default.
        "tests/unit/live/test_runner_shadow_cycle.py": 99784,  # exec depth readiness stub signature and result.
        "tests/unit/live/test_runner_ledger.py": 63891,
        # venue-findings hardening: 2xx ack, ban horizon, unknown-outcome body and server-time cases.
        "tests/unit/live/test_rest.py": 62351,
        "tests/unit/live/test_executor.py": 195208,
        "tests/unit/live/test_data_refresh.py": 69181,
        "tests/lab/mhs/test_process_backtest.py": 140056,
        "tests/unit/live/test_strategy_book.py": 61830,  # ML tilt live book: warm-up, digest and boundary cases; ML tilt 1h-native settlement registry argument; trainer import from ml_tilt_training.
    }
    measured = {
        str(path): path.stat().st_size
        for path in Path("tests").rglob("*.py")
        if "__pycache__" not in path.parts
    }
    offenders = [
        str(path)
        for path in Path("tests").rglob("*.py")
        if "__pycache__" not in path.parts
        and path.stat().st_size > frozen_oversized.get(str(path), budget_bytes)
    ]
    assert offenders == [], f"files over the {budget_bytes}-byte test budget: {offenders}"
    _assert_frozen_entries_live(frozen_oversized, measured, budget_bytes, "test file size budget")


def test_baseline_regression_gates_are_green() -> None:
    """Marker: G2-G7 are covered by existing contract tests, not new ones.

    The real gate is the execution_command. This assertion only pins the
    files that must exist and stay green.
    """
    from pathlib import Path

    gates = [
        "tests/contract/test_param_single_source.py",
        "tests/contract/test_module_boundaries.py",
        "tests/contract/test_request_cli_parity.py",
        "tests/unit/test_deployment_assets.py",
    ]
    missing = [g for g in gates if not Path(g).exists()]
    assert missing == [], f"missing baseline gate files: {missing}"


def test_evaluation_package_has_no_pipeline_dependency() -> None:
    """Layer A never depends on the pipeline that consumes it."""
    import ast
    from pathlib import Path

    package = Path("src/lab/mhs/evaluation")
    assert package.is_dir(), "evaluation must be a package after P2"

    offenders: list[str] = []
    for path in package.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.ImportFrom) and node.module:
                names.append(node.module)
            elif isinstance(node, ast.Import):
                names.extend(a.name for a in node.names)
            if any(n.startswith("src.lab.mhs.pipeline") for n in names):
                offenders.append(f"{path}:{node.lineno}")

    assert offenders == [], f"evaluation package imports pipeline: {offenders}"


def test_stage_services_seam_is_deleted() -> None:
    """The cycle-hiding seam must not survive in any form."""
    from pathlib import Path

    assert not Path(
        "src/lab/mhs/stage_services.py"
    ).exists()
    assert not Path(
        "tests/lab/mhs/test_stage_services.py"
    ).exists()


def test_evaluation_facade_preserves_public_surface() -> None:
    """The split must not break a single existing import site."""
    import ast
    from pathlib import Path

    import src.lab.mhs.evaluation as ev

    wanted: set[str] = set()
    for root in ("src", "tests", "tools"):
        for path in Path(root).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.ImportFrom)
                    and node.module == "src.lab.mhs.evaluation"
                ):
                    wanted.update(a.name for a in node.names)

    wanted.discard("run_mhs_horizon_diagnostic")  # moved to diagnostic_run (P2)
    # Submodules in evaluation package (P2 split); callers import concrete component owners
    wanted.difference_update({"books", "committee", "concurrency", "fold_weights", "folds", "integrity"})
    missing = sorted(n for n in wanted if not hasattr(ev, n))
    assert missing == [], f"facade dropped names: {missing}"


def test_composition_root_owns_the_pipeline_edge() -> None:
    """Layer C imports the pipeline eagerly; no function-scoped seam remains."""
    import ast
    import inspect
    from pathlib import Path

    from src.lab.mhs.diagnostic_run import (
        run_mhs_horizon_diagnostic,
    )

    assert callable(run_mhs_horizon_diagnostic)

    path = Path("src/lab/mhs/diagnostic_run.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    top_level_lines = {node.lineno for node in tree.body}
    pipeline_imports = [
        (node.module, node.lineno in top_level_lines)
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module
        and node.module.startswith("src.lab.mhs.pipeline")
    ]
    assert pipeline_imports, "composition root must import the pipeline"
    assert all(is_top for _, is_top in pipeline_imports), (
        "pipeline imports must be module level, not function scoped"
    )
    assert inspect.isfunction(run_mhs_horizon_diagnostic)


def test_evaluation_modules_respect_size_budget() -> None:
    """No module in the split package may re-accrete into a monolith."""
    from pathlib import Path

    budget = 700
    # frozen at measured size; growth fails, shrink requires deleting/lowering the entry.
    allowlist: dict[str, int] = {
        # spec 34: settlement events survive the IPC spill.
        # spec 34 part 3: venue halts survive the IPC spill.
        "src/lab/mhs/evaluation/windows.py": 732,
        # Fold validation, shared train-reference reuse and fork scheduling form one lifecycle.
        "src/lab/mhs/evaluation/folds.py": 1084,
    }
    measured = {
        str(path): len(path.read_text(encoding="utf-8").splitlines())
        for path in Path("src/lab/mhs/evaluation").rglob("*.py")
    }
    offenders = {
        key: lines for key, lines in measured.items() if lines > allowlist.get(key, budget)
    }
    assert offenders == {}, f"modules over {budget} lines: {offenders}"
    _assert_frozen_entries_live(allowlist, measured, budget, "evaluation module size budget")


def test_execution_public_surface_preserved() -> None:
    """The split must not break a single existing execution import site."""
    import ast
    from pathlib import Path

    import src.engine.execution as execution

    wanted: set[str] = set()
    for root in ("src", "tests", "tools"):
        for path in Path(root).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.ImportFrom)
                    and node.module == "src.engine.execution"
                ):
                    wanted.update(a.name for a in node.names)

    missing = sorted(n for n in wanted if not hasattr(execution, n))
    assert missing == [], f"execution facade dropped names: {missing}"


def test_inventory_oracle_stays_out_of_production() -> None:
    """The single-panel ledger oracle must never be imported by ``src/``.

    It exists to certify the streamed accumulator ledger. A production import
    would let the thing being checked become the source it is checked against,
    so only the facade re-export (kept for test imports) is allowed.
    """
    import ast
    from pathlib import Path

    facade = Path("src/engine/execution/__init__.py")
    oracle = "simulated_inventory_ledger"
    offenders: list[tuple[str, int]] = []
    for path in Path("src").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
                imported = [alias.asname or alias.name.split(".")[0] for alias in node.names]
            else:
                modules = [node.module or ""]
                imported = [alias.name for alias in node.names]
                if node.level:
                    base = "src.engine.execution" if path.parent.name == "execution" else ""
                    modules = [f"{base}{'.' * node.level}{modules[0]}"]
            reaches_ledger = any(
                module == "src.engine.execution.ledger"
                or (path.parent == facade.parent and module == "ledger")
                for module in modules
            )
            # `from src.engine.execution import ledger` / `from . import ledger` bind the oracle module itself.
            imports_package = isinstance(node, ast.ImportFrom) and (
                node.module == "src.engine.execution"
                or (node.level == 1 and node.module is None and path.parent == facade.parent)
            )
            reaches_ledger = reaches_ledger or (imports_package and "ledger" in imported)
            if path != facade and (reaches_ledger or oracle in imported):
                offenders.append((str(path), node.lineno))

    assert offenders == [], (
        f"production modules import the inventory oracle {oracle!r}: {sorted(offenders)}"
    )


def test_no_method_exceeds_length_budget() -> None:
    """A 700-line method is unreadable; consume() must stay decomposed.

    Scoped to accumulator.py, the sole module this phase authorizes
    decomposing methods in.
    """
    import ast
    from pathlib import Path

    budget = 260
    path = Path("src/engine/execution/accumulator.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    offenders: dict[str, int] = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        span = (node.end_lineno or node.lineno) - node.lineno
        if span > budget:
            offenders[f"{path}::{node.name}"] = span

    assert offenders == {}, f"accumulator methods over {budget} lines: {offenders}"


def test_execution_module_size_budget_with_allowlist() -> None:
    """One documented exemption: the cohesive stateful accumulator class.

    The state machine stays in one class by design.
    """
    from pathlib import Path

    default_budget = 700
    # frozen at measured size; growth fails, shrink requires deleting/lowering the entry.
    # spec 34: causal settlement interleaving and delivery cutoff.
    # spec 34 part 3: announcement intent policy and venue-halt deferral.
    allowlist = {"src/engine/execution/accumulator.py": 2215,  # release-bar submit price guard.
                  # spec 34 part 3: venue-halt registry binding on the window stream.
                  "src/engine/execution/window_stream.py": 704}

    measured = {
        str(path): len(path.read_text(encoding="utf-8").splitlines())
        for path in Path("src/engine/execution").rglob("*.py")
    }
    offenders: dict[str, int] = {
        key: lines for key, lines in measured.items() if lines > allowlist.get(key, default_budget)
    }

    assert offenders == {}, f"modules over budget: {offenders}"
    assert not Path("src/lab/mhs/execution").exists(), "moved package must be gone"
    _assert_frozen_entries_live(allowlist, measured, default_budget, "execution module size budget")


def test_source_module_size_budget() -> None:
    """Standing guard against monolith regrowth (see ADR_20260902)."""
    from pathlib import Path

    default_budget = 700
    # frozen at measured size; growth fails, shrink requires deleting/lowering the entry.
    allowlist = {
        # spec 34: causal settlement interleaving and delivery cutoff.
        # spec 34 part 3: announcement intent policy and venue-halt deferral.
        "src/engine/execution/accumulator.py": 2215,  # release-bar submit price guard.
        # spec 34 part 3: venue-halt registry binding on the window stream.
        "src/engine/execution/window_stream.py": 704,
        # Cycle phases stay co-located to preserve runtime module-global test seams;
        # explicit phase contracts add lines while reducing orchestration complexity.
        # spec 17: venue snapshot passthrough, disabled-collection audit, genesis alert.
        "src/live/runner.py": 2182,  # short guard booking/arming calls and manifest key; live_risk_overlay_digest for the C2 acceptance binding; C2 run-manifest overlay/haircut/role keys; ML tilt run-manifest keys and append-only model check; exec depth readiness gate wiring; paper tape feed lifecycle and execution latency audit (warn threshold); read-only manifest check for the deploy preflight.
        # spec 17: mainnet refuse-to-start gate (fail loud before any venue call).
        "src/live/scheduler.py": 1189,  # C2 follower refresh wait and shared-writer skips; IP-ban aware retry backoff; pre-release kline prefetch slots.
        "src/live/alerting.py": 729,  # short guard triggered/stale-plan cards; C2 follower run-id alert prefix and dedupe key; ML tilt staged boundary events (scheduled and model-ready NOTICE, job-status WARN copy).
        # Shared post/unknown-submission primitives retain the executor lifecycle and contracts.
        "src/live/executor.py": 2237,  # flip close-leg gate, window budget, identity guard; paper tape-through fills.
        "src/live/tax_ledger.py": 1209,
        "src/live/rest.py": 930,  # process-wide IP-ban horizon, unknown-outcome mutation bodies, server clock.
        # spec 38 part 1: MhsResourceMeasurement canonical home (moved from contracts).
        "src/core/resources.py": 937,
        "src/lab/mhs/evidence.py": 1267,
        "src/lab/mhs/deploy_gate.py": 723,
        "src/lab/mhs/scaling.py": 892,
        "src/lab/mhs/app/supervisor.py": 1214,
        "src/lab/mhs/reporting/inventory.py": 741,
        "src/lab/mhs/backtest/paths.py": 849,
        "src/lab/mhs/backtest/journal.py": 1081,
        # spec 34 part 1: I6 settlement-registry audit gate before the replay stream.
        "src/lab/mhs/backtest/inventory.py": 880,
        # spec 34: settlement events survive the IPC spill.
        # spec 34 part 3: venue halts survive the IPC spill.
        "src/lab/mhs/evaluation/windows.py": 732,
        # Unified MhsDiagnosticRequest carries per-field CLI/validation metadata as the single schema source (spec 10 parts 2-3).
        # Freeze the existing fold lifecycle; further growth requires decomposition.
        "src/lab/mhs/evaluation/folds.py": 1084,
        # spec 34 part 3: build-venue-halts operator command next to build-settlement-registry.
        # spec 43 part 1: collect-delisting-announcements operator command and atomic evidence write.
        # spot-universe registration only; the command body lives in data_spot_universe.py.
        "src/cli/commands/data.py": 737,  # ml-history-sync operator command (ML tilt history store).
        # Declare-once request schema: each MHS option is exactly one field plus CLI metadata.
        "src/lab/mhs/contracts.py": 878,
        # Checkpoint advancement, retention and the loop stay co-located for review;
        # _run_retention_pass persists the checkpoint and is not split out.
        "src/market_data/streams/normalizer.py": 1113,
        # LiveSettings resolved path accessors (spec 20) stay on the settings model
        # so call-site default seams keep resolving lazily at call time.
        # spec 17: live modes skip run-scoped tax ledger derivation (account-scoped venue ledger).
        "src/live/settings.py": 845,  # short guard loss fraction, slippage and plan path; C2 follower role gate, vol-aware clip ref and Kelly haircut settings; ML tilt model dir with mainnet refusal; exec depth readiness gate timeout; paper tape (incl. its own aggTrade stream URL) and release-latency settings.
        # Drill transport-fault scenarios share one wire-record helper set; splitting would duplicate it.
        "src/live/testnet_drill/scenarios/transport_faults.py": 710,
        # ML tilt (C1) research path: model-dir request field, scoring-range bound and digest guards.
        "src/engine/strategy_backtest.py": 858,  # definition_signal_digest; research vol-aware clip overlay request field and digest; ML tilt 1h-native training source mode; snapshot feature import.
        # ML tilt (C1): strategy/account --ml-tilt-models and the ml-train command.
        "src/cli/commands/backtest.py": 880,  # definition digest journaled with holdout looks; --vol-aware-clip-ref / --kelly-mean-haircut flags and overlay holdout-look digest; ml-train 1h-native source and beyond_until line; ml-boundary-job subcommand; release source planes before fit; trainer import outside release-digested ml_tilt.py.
    }
    measured = {
        str(path): len(path.read_text(encoding="utf-8").splitlines())
        for path in Path("src").rglob("*.py")
    }
    offenders: dict[str, int] = {
        key: lines for key, lines in measured.items() if lines > allowlist.get(key, default_budget)
    }

    assert offenders == {}, (
        f"modules over budget: {offenders}. Split it, or add a documented "
        f"allowlist entry with a stated reason."
    )
    _assert_frozen_entries_live(allowlist, measured, default_budget, "source module size budget")


def test_no_import_cycles_between_packages() -> None:
    """Standing guard: no NEW cycle may appear at package granularity."""
    import ast
    from collections import defaultdict
    from pathlib import Path

    # P5 amendment (ADR_20260902): parent/child edges are facade re-exports,
    # not cycles. Sanctioned pairs pre-date P5 or represent intentional handoff
    # boundaries (live handoff, market data collection, backtest evidence).
    sanctioned = {
        frozenset({"live", "mhs"}),
        frozenset({"mhs", "market_data.services"}),
        frozenset({"backtests", "mhs"}),
        frozenset({"live", "market_data.streams"}),
    }

    edges: dict[str, set[str]] = defaultdict(set)
    for path in Path("src").rglob("*.py"):
        pkg = ".".join(path.relative_to("src").parts[:-1]) or "root"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            mods: list[str] = []
            if isinstance(node, ast.ImportFrom) and node.module:
                mods.append(node.module)
            elif isinstance(node, ast.Import):
                mods.extend(a.name for a in node.names)
            for mod in mods:
                if not mod.startswith("src."):
                    continue
                target = ".".join(mod.split(".")[1:-1]) or "root"
                if not target or target == pkg:
                    continue
                if target.startswith(pkg + ".") or pkg.startswith(target + "."):
                    continue  # facade re-export between parent and child
                edges[pkg].add(target)

    cycles: list[tuple[str, str]] = [
        (a, b)
        for a, deps in edges.items()
        for b in deps
        if a in edges.get(b, set()) and frozenset({a, b}) not in sanctioned
    ]
    assert cycles == [], f"package import cycles: {sorted(cycles)}"


def test_no_function_exceeds_length_budget() -> None:
    """Standing guard against unreviewable mega-functions."""
    import ast
    from pathlib import Path

    budget = 250
    # frozen at measured size; growth fails, shrink requires deleting/lowering the entry.
    frozen = {
        "src/live/runner.py::run_shadow_cycle": 446,  # short guard booking and arming calls; exec depth readiness gate wiring; paper tape feed and latency audit.
        # spec 17: mainnet refuse-to-start gate (fail loud before any venue call).
        "src/live/scheduler.py::run_daemon": 371,  # follower prune resolution (+1 line); pre-release prefetch slot loop; ML tilt staged boundary alert loop (+4 lines over the retrain-due block).
        "src/live/strategy_signal.py::run_strategy_signal_step": 347,  # C2 vol-aware clip and Kelly haircut policy (+9 lines); ML tilt warm-up panel and boundary report; next-boundary trainable_from (+4 lines); phase timing line (+5 lines); scaled shadow sizing context persistence (+8 lines).
        "src/engine/account_ledger.py::replay_account": 282,
        "src/lab/mhs/evaluation/windows.py::_book_outcome": 368,
        "src/engine/execution/window_stream.py::_iter_mhs_execution_windows": 382,
        "src/lab/mhs/backtest/paths.py::run_process_paths": 261,
        # spec 34 part 1: I6 settlement-registry audit gate before the replay stream.
        "src/lab/mhs/backtest/inventory.py::evaluate_process_inventory_backtest": 293,
        "src/lab/mhs/discovery.py::select_horizon_by_discovery_qualification": 270,
        "src/lab/mhs/pipeline/stages/committee.py::build_committee": 278,
    }
    measured: dict[str, int] = {}
    offenders: dict[str, int] = {}
    for path in Path("src").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            span = (node.end_lineno or node.lineno) - node.lineno
            key = f"{path}::{node.name}"
            measured[key] = max(measured.get(key, 0), span)
            if span > frozen.get(key, budget):
                offenders[key] = span

    assert offenders == {}, f"functions over {budget} lines: {offenders}"
    _assert_frozen_entries_live(frozen, measured, budget, "function length budget")


def test_docs_reference_no_ephemeral_spec_paths() -> None:
    """Specs are purged at sync; code must cite ADR ids instead."""
    from pathlib import Path

    offenders = [
        str(path)
        for path in Path("src").rglob("*.py")
        if "docs/specs/" in path.read_text(encoding="utf-8")
    ]
    assert offenders == [], f"src cites ephemeral spec paths: {offenders}"


def test_architecture_docs_within_line_limit() -> None:
    """.agents/rules/documentation.md §4: 300-line ceiling per doc."""
    from pathlib import Path

    offenders = {
        str(path): len(path.read_text(encoding="utf-8").splitlines())
        for path in Path("docs/architecture").glob("*.md")
        if len(path.read_text(encoding="utf-8").splitlines()) > 300
    }
    assert offenders == {}, f"architecture docs over 300 lines: {offenders}"


def test_deleted_trees_stay_deleted() -> None:
    """P1/P4 removed legacy/; nothing may reintroduce them.

    Standing guard consolidated from the retired throwaway
    tests/contract/test_refactor_p1.py and test_refactor_p4.py.
    (spec 38 part 2 recreates src/core, src/strategy, src/engine and
    src/evaluation as the deployable layers, so they are no longer guarded.)
    """
    import ast
    from pathlib import Path

    for name in ("legacy",):
        assert not Path(name).exists(), f"deleted tree reappeared: {name}"

    stale_prefixes = ("legacy",)
    offenders: list[str] = []
    for root in ("src", "tests", "tools"):
        for path in Path(root).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                mods: list[str] = []
                if isinstance(node, ast.ImportFrom) and node.module:
                    mods.append(node.module)
                elif isinstance(node, ast.Import):
                    mods.extend(a.name for a in node.names)
                if any(
                    m == prefix or m.startswith(prefix + ".")
                    for m in mods
                    for prefix in stale_prefixes
                ):
                    offenders.append(str(path))
                    break

    assert offenders == [], f"modules still import a deleted tree: {offenders}"


def test_frozen_entries_live_rejects_missing_key() -> None:
    """Live-entry helper rejects a frozen key absent from the measurement."""
    import pytest

    with pytest.raises(AssertionError, match=r"a\.py::f"):
        _assert_frozen_entries_live({"a.py::f": 300}, {}, 250, "function length budget")


def test_frozen_entries_live_rejects_compliant_key() -> None:
    """Live-entry helper rejects a frozen key that no longer exceeds the budget."""
    import pytest

    with pytest.raises(AssertionError, match=r"a\.py"):
        _assert_frozen_entries_live({"a.py": 900}, {"a.py": 650}, 700, "source module size budget")


def test_frozen_entries_live_accepts_oversized_key() -> None:
    """Live-entry helper accepts a frozen key that still exceeds the budget."""
    _assert_frozen_entries_live({"a.py": 900}, {"a.py": 850}, 700, "source module size budget")
