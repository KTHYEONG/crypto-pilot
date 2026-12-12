"""ML tilt boundary retrain deploy assets: timer window, service alerting, compose isolation, run.sh gating."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "deploy" / "ml-train"


def _compose_block(name: str) -> str:
    lines = (ROOT / "docker-compose.yml").read_text(encoding="utf-8").splitlines()
    start = lines.index(f"  {name}:")
    block: list[str] = []
    for line in lines[start + 1 :]:
        if line.startswith("  ") and not line.startswith("   "):
            break
        block.append(line)
    return "\n".join(block)


def _minutes(hhmm: str) -> int:
    hours, minutes = hhmm.split(":")
    return int(hours) * 60 + int(minutes)


def test_ml_train_timer_avoids_quiet_windows() -> None:
    timer = (DEPLOY / "crypto-pilot-ml-train.timer").read_text(encoding="utf-8").splitlines()
    service = (DEPLOY / "crypto-pilot-ml-train.service").read_text(encoding="utf-8")
    assert "Persistent=false" in timer
    assert "AccuracySec=1min" in timer
    starts = sorted(
        _minutes(f"{h}:{m}") for h, m in re.findall(r"OnCalendar=\*-\*-\* (\d\d):(\d\d):00 UTC", "\n".join(timer))
    )
    assert starts == [_minutes("00:20"), _minutes("21:25")]
    timeout = re.search(r"TimeoutStartSec=(\d+)min", service)
    assert timeout is not None
    quiet_start, quiet_end = _minutes("22:40"), _minutes("00:15")
    for start in starts:
        end = start + int(timeout.group(1))
        assert start < quiet_start
        assert start >= quiet_end
        assert end <= quiet_start


def test_ml_train_service_alerts_on_failure_and_tolerates_deferral() -> None:
    service = (DEPLOY / "crypto-pilot-ml-train.service").read_text(encoding="utf-8").splitlines()
    assert "Type=oneshot" in service
    assert "Nice=10" in service
    assert "OnFailure=kca-alert@%n.service" in service
    assert "SuccessExitStatus=75" in service
    run_sh = (DEPLOY / "run.sh").read_text(encoding="utf-8")
    training_cap = re.search(r"timeout --signal=TERM --kill-after=60 (\d+)m ", run_sh)
    assert training_cap is not None
    unit_timeout = re.search(r"TimeoutStartSec=(\d+)min", "\n".join(service))
    assert unit_timeout is not None
    assert int(training_cap.group(1)) + 1 < int(unit_timeout.group(1))  # +1 min: timeout --kill-after
    assert "ExecStart=%h/crypto-pilot/deploy/ml-train/run.sh" in service


def test_deploy_workflow_installs_and_enables_ml_train_unit() -> None:
    workflow = (ROOT / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8")
    assert 'deploy/ml-train/run.sh "$REMOTE_USER@$HOST:~/crypto-pilot/deploy/ml-train/run.sh.new"' in workflow
    assert "deploy/ml-train/crypto-pilot-ml-train.timer" in workflow
    reload_at = workflow.index("systemctl --user daemon-reload")
    assert workflow.index("mv -f ~/crypto-pilot/deploy/ml-train/run.sh.new") < reload_at
    assert workflow.index("chmod +x ~/crypto-pilot/deploy/ml-train/run.sh") < reload_at
    enable = workflow.index("systemctl --user enable --now crypto-pilot-ml-train.timer")
    assert enable > workflow.index("vps_verify_stable")


def test_compose_ml_train_isolated() -> None:
    sync = _compose_block("ml-history-sync")
    train = _compose_block("ml-train")
    assert "mem_limit: 1g" in sync
    assert "mem_limit: 4g" in train
    for block in (sync, train):
        assert 'profiles: ["ml-train"]' in block
        assert 'restart: "no"' in block
        assert "env_file" not in block
        assert "init: true" in block
    assert "./data/ml_history:/app/data/futures:ro" in train
    assert "/home/ubuntu/quant-strategy-store:/run/strategy-store:ro" in train
    assert "CRYPTO_STRATEGY_STORE=/run/strategy-store/current" in train
    assert "./data/ml_history:/app/data/ml_history" in sync
    assert '"data", "ml-history-sync"' in sync
    assert '"--store-root", "/app/data/ml_history"' in sync
    assert '"ml-boundary-job"' in train
    assert '"/app/data/state/ml_tilt_train/status.json"' in train


def _stub_docker(bin_dir: Path, calls: Path) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    stub = bin_dir / "docker"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        'echo "$*" >> "$ML_TRAIN_TEST_CALLS"\n'
        'case "$*" in\n'
        '  *ml-history-sync*) exit "${ML_TRAIN_TEST_SYNC_RC:-0}" ;;\n'
        '  *) exit "${ML_TRAIN_TEST_TRAIN_RC:-0}" ;;\n'
        "esac\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)


def _run_sh(tmp_path: Path, now: str, *, sync_rc: int = 0, train_rc: int = 0) -> tuple[int, Path, Path]:
    bin_dir = tmp_path / "bin"
    calls = tmp_path / "docker_calls.txt"
    _stub_docker(bin_dir, calls)
    log_dir = tmp_path / "logs"
    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "CRYPTO_PILOT_ROOT": str(tmp_path / "root"),
        "LOG_DIR": str(log_dir),
        "ML_TRAIN_NOW_UTC": now,
        "ML_TRAIN_TEST_CALLS": str(calls),
        "ML_TRAIN_TEST_SYNC_RC": str(sync_rc),
        "ML_TRAIN_TEST_TRAIN_RC": str(train_rc),
        "HOME": str(tmp_path),
    }
    proc = subprocess.run(  # noqa: S603 -- fixed script under test
        ["bash", str(DEPLOY / "run.sh")],  # noqa: S607 -- bash resolved from PATH, stub docker first
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, calls, log_dir


def test_run_sh_quiet_window_and_lock(tmp_path: Path) -> None:
    code, calls, log_dir = _run_sh(tmp_path, "23:00")

    assert code == 0
    assert not calls.exists(), "docker must not run inside the quiet window"
    logs = list(log_dir.glob("crypto-pilot-ml-train-*.log"))
    assert len(logs) == 1
    assert "status=quiet" in logs[0].read_text(encoding="utf-8")


def test_run_sh_failed_sync_skips_training(tmp_path: Path) -> None:
    code, calls, _ = _run_sh(tmp_path, "21:25", sync_rc=5)

    assert code == 5
    lines = calls.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert "ml-history-sync" in lines[0]


def test_run_sh_runs_sync_then_train_and_propagates_code(tmp_path: Path) -> None:
    code, calls, _ = _run_sh(tmp_path, "21:25", train_rc=3)

    assert code == 3
    lines = calls.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert "ml-history-sync" in lines[0]
    assert "ml-train" in lines[1]


def test_run_sh_placed_path_exits_zero(tmp_path: Path) -> None:
    code, calls, _ = _run_sh(tmp_path, "21:25")

    assert code == 0
    assert len(calls.read_text(encoding="utf-8").splitlines()) == 2
