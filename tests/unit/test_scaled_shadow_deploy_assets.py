"""Scaled shadow daily timer deploy assets: timer window, service alerting, run.sh gating, workflow wiring."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "deploy" / "scaled-shadow"


def _minutes(hhmm: str) -> int:
    hours, minutes = hhmm.split(":")
    return int(hours) * 60 + int(minutes)


def test_scaled_shadow_timer_avoids_quiet_windows() -> None:
    timer = (DEPLOY / "crypto-pilot-scaled-shadow.timer").read_text(encoding="utf-8")
    service = (DEPLOY / "crypto-pilot-scaled-shadow.service").read_text(encoding="utf-8")
    assert "OnCalendar=*-*-* 16:30:00 UTC" in timer
    assert "Persistent=false" in timer
    assert "AccuracySec=1min" in timer
    assert "Unit=crypto-pilot-scaled-shadow.service" in timer
    timeout = re.search(r"TimeoutStartSec=(\d+)min", service)
    assert timeout is not None
    start = _minutes("16:30")
    assert start + int(timeout.group(1)) <= _minutes("21:25")
    assert start >= _minutes("00:15")
    assert start < _minutes("22:40")


def test_scaled_shadow_service_alerts_on_failure_and_tolerates_deferral() -> None:
    service = (DEPLOY / "crypto-pilot-scaled-shadow.service").read_text(encoding="utf-8").splitlines()
    assert "Type=oneshot" in service
    assert "Nice=10" in service
    assert "OnFailure=kca-alert@%n.service" in service
    assert "SuccessExitStatus=75" in service
    assert "ExecStart=%h/crypto-pilot/deploy/scaled-shadow/run.sh" in service
    run_sh = (DEPLOY / "run.sh").read_text(encoding="utf-8")
    training_cap = re.search(r"timeout --signal=TERM --kill-after=60 (\d+)m ", run_sh)
    assert training_cap is not None
    unit_timeout = re.search(r"TimeoutStartSec=(\d+)min", "\n".join(service))
    assert unit_timeout is not None
    assert int(training_cap.group(1)) + 1 < int(unit_timeout.group(1))  # +1 min: timeout --kill-after


def test_deploy_workflow_ships_and_enables_scaled_shadow_assets() -> None:
    workflow = (ROOT / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8")
    assert 'deploy/scaled-shadow/run.sh "$REMOTE_USER@$HOST:~/crypto-pilot/deploy/scaled-shadow/run.sh.new"' in workflow
    assert "deploy/scaled-shadow/crypto-pilot-scaled-shadow.timer" in workflow
    assert "deploy/scaled-shadow/crypto-pilot-scaled-shadow.service" in workflow
    reload_at = workflow.index("systemctl --user daemon-reload")
    assert workflow.index("mv -f ~/crypto-pilot/deploy/scaled-shadow/run.sh.new") < reload_at
    assert workflow.index("chmod +x ~/crypto-pilot/deploy/scaled-shadow/run.sh") < reload_at
    enable = workflow.index("systemctl --user enable --now crypto-pilot-scaled-shadow.timer")
    assert enable > workflow.index("vps_verify_stable")


def _stub_docker(bin_dir: Path) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    stub = bin_dir / "docker"
    stub.write_text(
        "#!/usr/bin/env bash\n"
        'echo "$*" >> "$SCALED_SHADOW_TEST_CALLS"\n'
        'exit "${SCALED_SHADOW_TEST_RC:-0}"\n',
        encoding="utf-8",
    )
    stub.chmod(0o755)


def _run_sh(tmp_path: Path, now: str, *, docker_rc: int = 0) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    bin_dir = tmp_path / "bin"
    calls = tmp_path / "docker_calls.txt"
    _stub_docker(bin_dir)
    log_dir = tmp_path / "logs"
    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "CRYPTO_PILOT_ROOT": str(tmp_path / "root"),
        "LOG_DIR": str(log_dir),
        "SCALED_SHADOW_NOW_UTC": now,
        "SCALED_SHADOW_TEST_CALLS": str(calls),
        "SCALED_SHADOW_TEST_RC": str(docker_rc),
        "HOME": str(tmp_path),
    }
    proc = subprocess.run(  # noqa: S603 -- fixed script under test
        ["bash", str(DEPLOY / "run.sh")],  # noqa: S607 -- bash resolved from PATH, stub docker first
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc, calls, log_dir


def test_run_sh_quiet_window_skips_docker(tmp_path: Path) -> None:
    proc, calls, log_dir = _run_sh(tmp_path, "23:00")

    assert proc.returncode == 0
    assert not calls.exists(), "docker must not run inside the quiet window"
    logs = list(log_dir.glob("crypto-pilot-scaled-shadow-*.log"))
    assert len(logs) == 1
    assert "status=quiet" in logs[0].read_text(encoding="utf-8")


def test_run_sh_invokes_c2_oneshot(tmp_path: Path) -> None:
    proc, calls, _ = _run_sh(tmp_path, "16:30")

    assert proc.returncode == 0
    lines = calls.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert "compose run --rm --no-deps -T mhs-live-c2 uv run python -m src.cli.main live scaled-shadow" in lines[0]


def test_run_sh_propagates_docker_rc(tmp_path: Path) -> None:
    proc, _, log_dir = _run_sh(tmp_path, "16:30", docker_rc=3)

    assert proc.returncode == 3
    logs = list(log_dir.glob("crypto-pilot-scaled-shadow-*.log"))
    assert "stage=scaled_shadow step=done rc=3" in logs[0].read_text(encoding="utf-8")
