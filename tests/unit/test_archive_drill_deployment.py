"""Deployment-asset guards for the archive mirror restore drill (timer window, alerting, workflow shipping)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_drill_timer_avoids_windows() -> None:
    import re

    base = ROOT / "deploy" / "archive-mirror"
    timer = (base / "crypto-pilot-archive-drill.timer").read_text(encoding="utf-8")
    service = (base / "crypto-pilot-archive-drill.service").read_text(encoding="utf-8")
    assert "OnCalendar=Sun *-*-* 03:30:00 UTC" in timer.splitlines()
    assert "Persistent=false" in timer.splitlines()
    timeout = re.search(r"TimeoutStartSec=(\d+)h(?:(\d+)min)?", service)
    assert timeout is not None
    start = 3 * 60 + 30
    end = start + int(timeout.group(1)) * 60 + int(timeout.group(2) or 0)
    assert end < 6 * 60 + 10


def test_drill_service_alerts_on_failure() -> None:
    service = (ROOT / "deploy" / "archive-mirror" / "crypto-pilot-archive-drill.service").read_text(encoding="utf-8")
    assert "OnFailure=kca-alert@%n.service" in service.splitlines()
    assert "SuccessExitStatus=75" in service.splitlines()
    assert "Type=oneshot" in service.splitlines()


def test_workflow_ships_archive_drill() -> None:
    workflow = (ROOT / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8")
    assert 'deploy/archive-mirror/drill.sh "$REMOTE_USER@$HOST:~/crypto-pilot/deploy/archive-mirror/drill.sh.new"' in workflow
    assert "deploy/archive-mirror/crypto-pilot-archive-drill.timer" in workflow
    assert "deploy/archive-mirror/crypto-pilot-archive-drill.service" in workflow
    enable = workflow.index("systemctl --user enable --now crypto-pilot-archive-drill.timer")
    assert enable > workflow.index("vps_verify_stable")
