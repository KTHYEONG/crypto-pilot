"""Wiring of the ``ops mirrored-raw-cleanup`` subcommands: arguments reach the application functions."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.application.ops import mirrored_raw_cleanup as cleanup
from src.application.ops import mirrored_raw_proof as proof_mod
from src.cli.main import build_root_parser


def test_prove_trades_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    calls: dict[str, object] = {}
    monkeypatch.setattr(cleanup, "list_remote_root", lambda rclone, root, **_: ())

    def fake_run(old_files, mirror_index, **kwargs):  # type: ignore[no-untyped-def]
        calls.update(kwargs, mirror_index=mirror_index, old_files=old_files)
        return ()

    monkeypatch.setattr(proof_mod, "run_trade_proofs", fake_run)
    args = build_root_parser().parse_args(
        [
            "ops", "mirrored-raw-cleanup", "prove-trades",
            "--mirror-index", str(tmp_path / "index"),
            "--work-dir", str(tmp_path / "work"),
            "--ledger", str(tmp_path / "ledger.jsonl"),
            "--rclone", "rclone",
        ]
    )
    args.handler(args)

    assert calls["remote_root"] == cleanup.CLEANUP_REMOTE_ROOT
    assert calls["mirror_remote_root"] == cleanup.CLEANUP_MIRROR_REMOTE_ROOT
    assert calls["ledger"] == tmp_path / "ledger.jsonl"
    assert "[DATA] prove-trades files=0 equal=0 unequal=0" in capsys.readouterr().out


def test_plan_wiring_writes_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(cleanup, "list_remote_root", lambda rclone, root, **_: ())
    seen: dict[str, object] = {}

    def fake_plan(old_files, coverage, sidecars, mirror_remote, proofs, *, now):  # type: ignore[no-untyped-def]
        seen.update(coverage=coverage, sidecars=tuple(sidecars), proofs=tuple(proofs), now=now)
        return cleanup.CleanupManifest(
            created_at=now.isoformat(),
            candidates=(),
            kept=(("metrics/BTCUSDT/2026-01-01.csv.zst", "revised"),),
        )

    monkeypatch.setattr(cleanup, "plan_cleanup", fake_plan)
    out = tmp_path / "manifest.json"
    args = build_root_parser().parse_args(
        [
            "ops", "mirrored-raw-cleanup", "plan",
            "--mirror-index", str(tmp_path / "index"),
            "--coverage", str(tmp_path / "archive"),
            "--trade-ledger", str(tmp_path / "ledger.jsonl"),
            "--out", str(out),
            "--rclone", "rclone",
        ]
    )
    args.handler(args)

    assert out.exists()
    assert set(seen["coverage"]) == {"metrics", "bookDepth", "aggTrades"}  # type: ignore[arg-type]
    assert seen["sidecars"] == ()
    assert seen["proofs"] == ()
    assert isinstance(seen["now"], datetime)
    assert seen["now"].tzinfo == UTC  # type: ignore[union-attr]
    printed = capsys.readouterr().out
    assert "[DATA] plan dataset=metrics kept:revised=1" in printed
    assert "manifest_sha256=" in printed


def test_apply_wiring_passes_manifest_and_hash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    seen: dict[str, object] = {}

    def fake_apply(manifest_path, *, expected_sha256, rclone, **_):  # type: ignore[no-untyped-def]
        seen.update(manifest_path=manifest_path, expected_sha256=expected_sha256, rclone=rclone)
        return {"deleted": 2, "already_deleted": 0, "kept": 3}

    monkeypatch.setattr(cleanup, "apply_manifest", fake_apply)
    args = build_root_parser().parse_args(
        [
            "ops", "mirrored-raw-cleanup", "apply",
            "--manifest", str(tmp_path / "m.json"),
            "--manifest-sha256", "ab" * 32,
            "--rclone", "rclone",
        ]
    )
    args.handler(args)

    assert seen == {"manifest_path": tmp_path / "m.json", "expected_sha256": "ab" * 32, "rclone": "rclone"}
    assert "[DATA] apply already_deleted=0 deleted=2 kept=3" in capsys.readouterr().out


@pytest.mark.parametrize("value", ["0", "-1", str((os.cpu_count() or 1) + 1)])
def test_prove_trades_workers_out_of_range_is_rejected(tmp_path: Path, value: str) -> None:
    with pytest.raises(SystemExit) as exc:
        build_root_parser().parse_args(
            [
                "ops", "mirrored-raw-cleanup", "prove-trades",
                "--mirror-index", str(tmp_path / "index"),
                "--work-dir", str(tmp_path / "work"),
                "--ledger", str(tmp_path / "ledger.jsonl"),
                "--workers", value,
            ]
        )
    assert exc.value.code == 2


def test_prove_trades_workers_accepts_cpu_count_bound(tmp_path: Path) -> None:
    args = build_root_parser().parse_args(
        [
            "ops", "mirrored-raw-cleanup", "prove-trades",
            "--mirror-index", str(tmp_path / "index"),
            "--work-dir", str(tmp_path / "work"),
            "--ledger", str(tmp_path / "ledger.jsonl"),
            "--workers", "1",
        ]
    )
    assert args.workers == 1
