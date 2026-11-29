"""Discord-primary + Gmail P0-only routing tests for crypto-pilot."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
from pydantic import SecretStr

from src.live import alerting, host_alert_contract

T0 = pd.Timestamp("2026-11-29T06:00:00Z")


def _settings(tmp_path: Path) -> Any:
    return SimpleNamespace(
        alert_webhook_url=None,
        alert_discord_webhook_critical=SecretStr("https://discord.com/api/webhooks/1/crit"),
        alert_discord_webhook_ops=SecretStr("https://discord.com/api/webhooks/2/ops"),
        alert_discord_webhook_api=SecretStr("https://discord.com/api/webhooks/3/api"),
        alert_gmail_user="bot@gmail.com",
        alert_gmail_app_password=SecretStr("app-pw"),
        alert_outbox_path=str(tmp_path / "alert_outbox.json"),
        alert_retry_backoff_s=60.0,
        alert_retry_backoff_max_s=1800.0,
        alert_outbox_max_age_s=259200.0,
        alert_outbox_retention_s=604800.0,
        alert_outbox_max_records=1000,
    )


def test_crypto_p0_p1_p2_discord_and_gmail_routing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _settings(tmp_path)
    discord_calls: list[tuple[str, dict[str, Any]]] = []
    email_events: list[str] = []

    def _fake_discord(url: str, payload: dict[str, Any], **_kw: Any) -> host_alert_contract.ChannelResult:
        discord_calls.append((url, payload))
        return host_alert_contract.ChannelResult("discord", True, True, 204)

    def _fake_email(**kwargs: Any) -> bool:
        email_events.append(str(kwargs["event"]))
        return True

    monkeypatch.setattr(host_alert_contract, "send_discord_webhook", _fake_discord)
    monkeypatch.setattr(alerting, "send_email_alert", _fake_email)

    # P0: recorder_unhealthy -> Discord #critical + Gmail
    alerting.dispatch_alert(cfg, event="recorder_unhealthy", detail="stalled", decision_time=T0, dedupe_key="k0", now=T0)
    assert discord_calls[-1][0].endswith("/1/crit")
    assert "🚨 [비상 · CRYPTO]" in discord_calls[-1][1]["embeds"][0]["title"]
    assert email_events == ["recorder_unhealthy"]

    # P1: data_refresh_failed -> Discord #critical ONLY (no Gmail on immediate or follow-up drain)
    alerting.dispatch_alert(cfg, event="data_refresh_failed", detail="timeout", decision_time=T0, dedupe_key="k1", now=T0)
    alerting.drain_alerts(cfg, now=T0 + pd.Timedelta(minutes=2))
    assert discord_calls[-1][0].endswith("/1/crit")
    assert email_events == ["recorder_unhealthy"]

    # P2: WARNING (data_degraded) & NOTICE (daemon_liveness_recovered) -> Discord #ops ONLY (never Gmail)
    alerting.dispatch_alert(cfg, event="data_degraded", detail="lag", decision_time=T0, dedupe_key="k2", now=T0)
    assert discord_calls[-1][0].endswith("/2/ops")
    alerting.dispatch_alert(cfg, event="daemon_liveness_recovered", detail="ok", decision_time=T0, dedupe_key="k3", now=T0)
    assert discord_calls[-1][0].endswith("/2/ops")
    assert "✅ [해결 · CRYPTO]" in discord_calls[-1][1]["embeds"][0]["title"]
    assert email_events == ["recorder_unhealthy"]


def test_crypto_p1_escalates_to_gmail_when_discord_down_past_threshold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _settings(tmp_path)
    email_events: list[str] = []

    monkeypatch.setattr(
        host_alert_contract,
        "send_discord_webhook",
        lambda _u, _p, **_kw: host_alert_contract.ChannelResult("discord", True, False, 503, "http_503", True),
    )
    monkeypatch.setattr(alerting, "send_email_alert", lambda **kw: (email_events.append(str(kw["event"])) or True))

    alerting.dispatch_alert(cfg, event="data_refresh_failed", detail="timeout", decision_time=T0, dedupe_key="k_fb", now=T0)
    assert email_events == []

    # After 16 minutes with Discord still failing -> Gmail fallback fires
    alerting.drain_alerts(cfg, now=T0 + pd.Timedelta(minutes=16))
    assert email_events == ["data_refresh_failed"]
