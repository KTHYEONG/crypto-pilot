"""Deployment-asset guards for the C2 paper follower daemon (compose service, recreate script, deploy workflow)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_deploy_assets_include_c2_follower_everywhere_c1_is_recreated() -> None:
    # Given
    root = ROOT
    compose = (root / "docker-compose.yml").read_text(encoding="utf-8")
    recreate = (root / "deploy" / "compose_recreate.sh").read_text(encoding="utf-8")
    workflow = (root / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8")

    # Then
    c2_block = compose.split("  mhs-live-c2:\n", 1)[1].split("  capture-blue:\n", 1)[0]
    assert "container_name: mhs-live-daemon-c2" in c2_block
    assert "LIVE_RECORD_RUN_ID=flow_mom_c2_volclip_k075_paper_20261220" in c2_block
    assert "LIVE_DAEMON_ROLE=follower" in c2_block
    assert "LIVE_PRIMARY_HEARTBEAT_PATH=/app/data/state/live_daemon_heartbeat.json" in c2_block
    assert "LIVE_HEARTBEAT_PATH=/app/data/state/runs/flow_mom_c2_volclip_k075_paper_20261220/daemon_heartbeat.json" in c2_block
    assert "LIVE_ALERT_OUTBOX_PATH=/app/data/state/runs/flow_mom_c2_volclip_k075_paper_20261220/alert_outbox.json" in c2_block
    assert "LIVE_VOL_AWARE_CLIP_REF=3.0" in c2_block
    assert "LIVE_KELLY_MEAN_HAIRCUT=0.25" in c2_block
    assert "./logs/c2:/app/logs" in c2_block
    assert "\"--state-path\", \"/app/data/state/runs/flow_mom_c2_volclip_k075_paper_20261220/daemon_last_run.json\"" in c2_block
    assert "mem_limit: 2g" in c2_block
    assert "mhs-live-c2" in recreate
    assert "mhs-live-daemon-c2" in recreate
    assert "mhs-live-daemon-c2" in workflow
    assert "mhs-live-c2" in workflow
    assert "flow_mom_c2_volclip_k075_paper_20261220/daemon_heartbeat.json" in workflow
