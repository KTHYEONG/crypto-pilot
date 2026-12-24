"""Opt-in webhook alerting for live daemon."""

from __future__ import annotations

import json
import logging
import smtplib
import urllib.request
from email.message import EmailMessage
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from src.live.alert_outbox import AlertChannel

logger = logging.getLogger("LiveAlerting")

ALERT_WEBHOOK_TIMEOUT_S: int = 10

SMTP_HOST: str = "smtp.gmail.com"
SMTP_PORT: int = 587
ALERT_EMAIL_TIMEOUT_S: int = 10
# Mail is reserved for operator-actionable events; NOTICE (success/recovery/info) stays in the outbox and logs.
EMAIL_SEVERITIES: frozenset[str] = frozenset({"WARNING", "CRITICAL"})
EMAIL_SUBJECT_TAGS: dict[str, str] = {"CRITICAL": "실패", "WARNING": "경고", "NOTICE": "알림"}
# Host paths (repo root on the VPS) holding the full evidence for an alert.
EMAIL_EVIDENCE_HINT: str = "~/crypto-pilot/logs/live/daemon.log · data/state/alert_outbox.json · docker logs --tail 200 mhs-live-daemon"


def event_severity(event: str) -> str:
    """Return the severity label of ``event`` from EVENT_INFO, or CRITICAL when unregistered."""
    info = EVENT_INFO.get(event)
    if info is None:
        return "CRITICAL"
    return str(info.get("severity_label", "CRITICAL"))


def _secret_str_value(raw: Any) -> str:
    if raw is None:
        return ""
    if hasattr(raw, "get_secret_value"):
        return str(raw.get_secret_value() or "").strip()
    return str(raw).strip()


def _discord_config_from_settings(settings: Any) -> Any:
    from src.live.host_alert_contract import DiscordConfig, is_valid_discord_webhook_url

    legacy = _secret_str_value(getattr(settings, "alert_webhook_url", None))
    legacy_discord = legacy if is_valid_discord_webhook_url(legacy) else ""
    critical = _secret_str_value(getattr(settings, "alert_discord_webhook_critical", None)) or legacy_discord
    ops = _secret_str_value(getattr(settings, "alert_discord_webhook_ops", None)) or critical
    api = _secret_str_value(getattr(settings, "alert_discord_webhook_api", None)) or ops
    return DiscordConfig(critical_url=critical, ops_url=ops, api_url=api)


def _has_discord_webhooks(settings: Any) -> bool:
    cfg = _discord_config_from_settings(settings)
    return bool(cfg.critical_url or cfg.ops_url or cfg.api_url)


def _build_crypto_alert_card(
    *,
    event: str,
    detail: str,
    now: pd.Timestamp,
) -> Any:
    from src.live.host_alert_contract import AlertCard, classify_tier

    info = EVENT_INFO.get(event, {**UNREGISTERED_EVENT_INFO, "title": event})
    severity = str(info.get("severity_label", "CRITICAL"))
    resolved = event.endswith("_recovered") or event == "ledger_resynced"
    tier = classify_tier("crypto", event, resolved=resolved, ops_only=(severity != "CRITICAL"))
    try:
        occurred = pd.Timestamp(now).to_pydatetime()
    except Exception:  # noqa: BLE001
        occurred = None
    return AlertCard(
        project="crypto",
        summary=str(info.get("title", event)),
        tier=tier,
        situation=str(info.get("impact", event)),
        auto_action="데몬 자동 감시 및 아웃박스 재시도 유지 중",
        operator_action=str(info.get("action", "live status 및 데몬 로그 확인")).splitlines()[0],
        cause_hint=str(detail or ""),
        occurred_at=occurred,
        resolved=resolved,
    )


def post_alert(
    webhook_url: str | None,
    *,
    event: str,
    detail: str,
    decision_time: pd.Timestamp | None,
    now: pd.Timestamp,
) -> bool:
    if not webhook_url:
        return False
    from src.live.host_alert_contract import (
        AlertTier,
        build_discord_embed,
        is_valid_discord_webhook_url,
        send_discord_webhook,
    )

    if is_valid_discord_webhook_url(webhook_url):
        card = _build_crypto_alert_card(event=event, detail=detail, now=now)
        label = "Discord + Gmail" if card.tier is AlertTier.P0_EMERGENCY else "Discord 전용"
        embed = build_discord_embed(card, delivery_label=label)
        res = send_discord_webhook(webhook_url, embed, timeout_s=float(ALERT_WEBHOOK_TIMEOUT_S))
        if not res.ok:
            logger.warning("[SYS] alert discord webhook failed event=%s error=%s", event, res.error_code)
        return res.ok

    try:
        dt_iso = pd.Timestamp(decision_time).isoformat() if decision_time is not None else None
        ts_iso = pd.Timestamp(now).isoformat()
        payload = {
            "source": "mhs-live",
            "event": str(event),
            "detail": str(detail),
            "decision_time": dt_iso,
            "ts": ts_iso,
            "severity": event_severity(event),
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(  # noqa: S310
            webhook_url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=ALERT_WEBHOOK_TIMEOUT_S) as resp:  # noqa: S310
            status = getattr(resp, "status", None)
            if status is None:
                # fallback for older Python where getcode() is used
                try:
                    status = resp.getcode()
                except Exception:
                    status = 200
            return 200 <= int(status) < 300  # noqa: SIM103
    except Exception as exc:  # noqa: BLE001
        logger.warning("[SYS] alert webhook failed event=%s error=%s", event, exc)
        return False


EVENT_INFO: dict[str, dict[str, str]] = {
    "halt_streak": {
        "title": "연속 매매 중단 경보",
        "severity_badge": "🚨 긴급",
        "severity_label": "CRITICAL",
        "header_color": "#dc2626",
        "bg_color": "#fef2f2",
        "impact": "신호 계산 또는 체결 사이클 오류로 매매가 중단(HALT)되었습니다. 연속 누적으로 신규 주문이 생성되지 않습니다.",
        "action": "docker logs --tail 200 mhs-live-daemon\ndocker exec mhs-live-daemon uv run python -m src.cli.main live status",
    },
    "data_refresh_failed": {
        "title": "시세 데이터 갱신 실패",
        "severity_badge": "🚨 긴급",
        "severity_label": "CRITICAL",
        "header_color": "#dc2626",
        "bg_color": "#fef2f2",
        "impact": "거래소 시세 데이터 수집 실패 및 데이터 지연이 허용치를 초과하여 이번 사이클을 건너뜁니다 (AWAITING_DATA).",
        "action": "docker logs --tail 200 mhs-live-daemon\ndocker exec mhs-live-daemon uv run python -m src.cli.main data refresh-live-universe",
    },
    "day_skipped": {
        "title": "당일 리밸런스 스킵",
        "severity_badge": "🚨 긴급",
        "severity_label": "CRITICAL",
        "header_color": "#dc2626",
        "bg_color": "#fef2f2",
        "impact": "재시도 한도를 모두 소진해 이번 결정 시각의 리밸런스를 건너뛰고 다음 날로 진행했습니다. 기존 포지션은 조정 없이 유지됩니다.",
        "action": "docker logs --tail 200 mhs-live-daemon\ndocker exec mhs-live-daemon uv run python -m src.cli.main live status",
    },
    "state_corrupt": {
        "title": "데몬 상태 파일 손상",
        "severity_badge": "🚨 긴급",
        "severity_label": "CRITICAL",
        "header_color": "#dc2626",
        "bg_color": "#fef2f2",
        "impact": "데몬 상태 파일을 읽을 수 없어 사이클을 진행하지 않고 대기합니다. 자동으로 초기화하지 않습니다.",
        "action": "docker exec mhs-live-daemon cat /app/data/state/live_daemon_last_run.json\ndocker logs --tail 200 mhs-live-daemon",
    },
    "data_degraded": {
        "title": "시세 갱신 지연 (열화 모드 동작)",
        "severity_badge": "⚠️ 주의",
        "severity_label": "WARNING",
        "header_color": "#d97706",
        "bg_color": "#fffbeb",
        "impact": "최신 시세 수집에 일시적 지연/오류가 발생했으나 허용 범위 내이므로 캐시된 패널로 매매를 정상 속행합니다.",
        "action": "상태 모니터링 유지 (데몬 자동 재시도 루틴 진행 중)",
    },
    "ml_tilt_boundary_scheduled": {
        "title": "ML 틸트 재학습 경계 예정",
        "severity_badge": "🔔 알림",
        "severity_label": "NOTICE",
        "header_color": "#2563eb",
        "bg_color": "#eff6ff",
        "impact": "다음 경계 모델은 학습 가능 시점 이후 경계일 00:20 UTC에 VPS 학습 작업이 자동으로 학습합니다. 지금 할 일은 없습니다.",
        "action": "systemctl --user list-timers crypto-pilot-ml-train.timer",
    },
    "ml_tilt_model_ready": {
        "title": "ML 틸트 다음 경계 모델 배치 완료",
        "severity_badge": "🔔 알림",
        "severity_label": "NOTICE",
        "header_color": "#2563eb",
        "bg_color": "#eff6ff",
        "impact": "다음 재학습 경계의 ML 틸트 모델이 배치되어 경계일 신호 단계가 정상 진행될 수 있습니다.",
        "action": "docker exec mhs-live-daemon cat /app/data/state/ml_tilt_train/status.json",
    },
    "ml_tilt_retrain_due": {
        "title": "ML 틸트 다음 경계 모델 미배치 (학습 가능 시점 경과)",
        "severity_badge": "⚠️ 주의",
        "severity_label": "WARNING",
        "header_color": "#d97706",
        "bg_color": "#fffbeb",
        "impact": "학습 가능 시점이 지났지만 다음 경계 모델이 배치되지 않았습니다. 경계일까지 배치하지 않으면 그날 신호 단계가 HALT합니다.",
        "action": "tail -n 100 ~/logs/crypto-pilot-ml-train-$(date -u +%F).log\n# 수동 대체: 로컬 전체 1h 레이크에서 backtest ml-train --until <boundary date> --out data/state/models/flow_mom_ml_tilt --source-start 2021-01-01 실행 후 새 <boundary>.json만 VPS data/state/models/flow_mom_ml_tilt/에 복사",
    },
    "awaiting_params": {
        "title": "전략 파라미터 파일 대기 중",
        "severity_badge": "⚠️ 주의",
        "severity_label": "WARNING",
        "header_color": "#d97706",
        "bg_color": "#fffbeb",
        "impact": "전략 파라미터 파일이 없어 주문을 생성하지 않고 대기(AWAITING) 중입니다.",
        "action": "ls -la models/params/ 또는 data/state/ 에서 파일 존재 여부 확인",
    },
    "paper_funding_lag": {
        "title": "페이퍼 펀딩비 정산 지연",
        "severity_badge": "⚠️ 주의",
        "severity_label": "WARNING",
        "header_color": "#d97706",
        "bg_color": "#fffbeb",
        "impact": "보유 심볼의 펀딩비 데이터가 2회 정산 주기 이상 도착하지 않아 페이퍼 원장 펀딩 정산이 밀려 있습니다. 24시간을 넘기면 사이클이 HALT 됩니다.",
        "action": "docker logs --tail 200 mhs-live-daemon\ndocker exec mhs-live-daemon ls -la /app/data/futures/funding",
    },
    "paper_delisted_unresolved": {
        "title": "상장폐지 보유 심볼 미결 (합성 정산 없음)",
        "severity_badge": "🚨 긴급",
        "severity_label": "CRITICAL",
        "header_color": "#dc2626",
        "bg_color": "#fef2f2",
        "impact": "보유 중이던 심볼이 상장폐지 공지됐으나 거래소 실정산 증거가 없어 포지션·현금을 미결로 유지하고 신규 리스크를 중단했습니다.",
        "action": "docker exec mhs-live-daemon cat /app/data/state/live_position_ledger.json",
    },
    "delisting_settled": {
        "title": "상장폐지 포지션 정산 반영",
        "severity_badge": "🔔 알림",
        "severity_label": "NOTICE",
        "header_color": "#2563eb",
        "bg_color": "#eff6ff",
        "impact": "인도 완료된 상장폐지 심볼의 포지션을 원장에서 0으로 정산 반영했습니다.",
        "action": "docker exec mhs-live-daemon cat /app/data/state/live_position_ledger.json",
    },
    "orderbook_backup_impending": {
        "title": "오더북 데이터 백업 권장 안내",
        "severity_badge": "🔔 백업 권장",
        "severity_label": "NOTICE",
        "header_color": "#2563eb",
        "bg_color": "#eff6ff",
        "impact": "1년(365일) 보존 기한이 도래하여 약 7일 후부터 가장 오래된 실시간 오더북 스냅샷이 순차적으로 자동 삭제됩니다.",
        "action": '# 로컬 PC 터미널에서 실행하여 오더북 데이터 다운로드\nrsync -avz -e "ssh -i <SSH_KEY_PATH>" <USER>@<SERVER_IP>:~/crypto-pilot/data/state/live_orderbook/ ./data/state/live_orderbook/',
    },
    "data_quarantine": {
        "title": "신호 입력 심볼 격리",
        "severity_badge": "⚠️ 주의",
        "severity_label": "WARNING",
        "header_color": "#d97706",
        "bg_color": "#fffbeb",
        "impact": "일부 심볼의 시세 파일이 손상되었거나 결정 봉이 없어 한도 내에서 이번 신호 계산에서 제외했습니다. 보유 심볼과 기준 심볼은 제외하지 않고 중단합니다.",
        "action": "docker exec mhs-live-daemon cat /app/data/state/signal_quarantine.json\ndocker exec mhs-live-daemon uv run python -m src.cli.main data repair-ohlcv --symbol <SYMBOL>",
    },
    "cycle_interrupted": {
        "title": "결정 사이클 중단 후 재시작",
        "severity_badge": "⚠️ 주의",
        "severity_label": "WARNING",
        "header_color": "#d97706",
        "bg_color": "#fffbeb",
        "impact": "the interrupted decision day is resumed from the committed ledger/venue state; fills executed before the interruption are recovered from the order journal",
        "action": "docker logs --tail 200 mhs-live-daemon\ndocker exec mhs-live-daemon uv run python -m src.cli.main live status",
    },
    "refresh_incomplete": {
        "title": "필수 심볼 시세 미갱신",
        "severity_badge": "⚠️ 주의",
        "severity_label": "WARNING",
        "header_color": "#d97706",
        "bg_color": "#fffbeb",
        "impact": "원장·배포 가중치가 의존하는 필수 심볼이 디스크 검증에서 current가 아니어서 strategy 단계가 fail-closed로 중단될 수 있습니다.",
        "action": "docker logs --tail 200 mhs-live-daemon",
    },
    "venue_capture_failed": {
        "title": "베뉴 규칙 스냅샷 수집 실패",
        "severity_badge": "⚠️ 주의",
        "severity_label": "WARNING",
        "header_color": "#d97706",
        "bg_color": "#fffbeb",
        "impact": "당일 베뉴 규칙 스냅샷 수집이 실패했습니다. 기존 스냅샷으로 진행하며 다음 시도에서 재수집합니다.",
        "action": "docker logs --tail 200 mhs-live-daemon",
    },
    "venue_rules_stale": {
        "title": "베뉴 규칙 스냅샷 노후",
        "severity_badge": "⚠️ 주의",
        "severity_label": "WARNING",
        "header_color": "#d97706",
        "bg_color": "#fffbeb",
        "impact": "사용 중인 베뉴 규칙 스냅샷이 경고 기준보다 오래되었습니다. 증거금 래더가 최신이 아닐 수 있습니다.",
        "action": "docker logs --tail 200 mhs-live-daemon",
    },
    "daemon_crashed": {
        "title": "라이브 데몬 프로세스 크래시",
        "severity_badge": "🚨 긴급",
        "severity_label": "CRITICAL",
        "header_color": "#dc2626",
        "bg_color": "#fef2f2",
        "impact": "데몬 최상위 루프가 예외로 종료되었습니다. 컨테이너 재시작 정책으로 재기동되며 반복되면 크래시 루프입니다.",
        "action": "cat logs/live/daemon.log | tail -200\ndocker ps --filter name=mhs-live-daemon",
    },
    "cycle_complete": {
        "title": "일일 리밸런스 완료",
        "severity_badge": "🔔 알림",
        "severity_label": "NOTICE",
        "header_color": "#2563eb",
        "bg_color": "#eff6ff",
        "impact": "결정 사이클이 정상 완료되었습니다. 이 메일이 오지 않는 날은 데몬·VPS·알림 채널 이상을 의심하세요.",
        "action": "docker exec mhs-live-daemon uv run python -m src.cli.main live status",
    },
    "recorder_unhealthy": {
        "title": "레코더 수집 이상 (실시간 마켓 데이터 중단)",
        "severity_badge": "🚨 긴급",
        "severity_label": "CRITICAL",
        "header_color": "#dc2626",
        "bg_color": "#fef2f2",
        "impact": "라이브 전용 마켓 데이터(청산/호가/프리미엄 인덱스) 수집이 중단되거나 정체되었습니다. 해당 데이터는 아카이브에 없어 나중에 다시 내려받을 수 없습니다.",
        "action": "docker ps --filter name=market-capture --filter name=market-normalizer\ndocker logs --tail 200 market-capture-blue  # 또는 market-capture-green (활성 슬롯)\ndocker logs --tail 200 market-normalizer\ncat ~/crypto-pilot/data/live_capture/raw/capture_*.json\ncat ~/crypto-pilot/data/live_capture/recorder_heartbeat.json\ntail -200 ~/crypto-pilot/logs/capture/capture_*.log ~/crypto-pilot/logs/normalizer/*.log",
    },
    "recorder_recovered": {
        "title": "레코더 수집 복구",
        "severity_badge": "🔔 알림",
        "severity_label": "NOTICE",
        "header_color": "#2563eb",
        "bg_color": "#eff6ff",
        "impact": "레코더 상태 검사가 전부 다시 통과했습니다. 중단 구간은 커버리지/갭 기록에서 확인할 수 있습니다.",
        "action": "docker exec mhs-live-daemon cat /app/data/live_capture/recorder_heartbeat.json",
    },
    "intent_reject_cluster": {
        "title": "동일 거절 코드 다종목 발생",
        "severity_badge": "⚠️ 주의",
        "severity_label": "WARNING",
        "header_color": "#d97706",
        "bg_color": "#fffbeb",
        "impact": "동일 거절 코드가 여러 종목에서 발생 — 필터/거래 규칙 파싱 이상 의심. 사이클은 중단하지 않고 관측만 합니다.",
        "action": "docker exec mhs-live-daemon uv run python -m src.cli.main live status",
    },
    "flip_open_blocked": {
        "title": "반대 포지션 전환 진입 레그 보류",
        "severity_badge": "⚠️ 주의",
        "severity_label": "WARNING",
        "header_color": "#d97706",
        "bg_color": "#fffbeb",
        "impact": "청산 레그가 끝나지 않아 진입 레그를 내지 못했습니다. 다음 결정까지 목표 대비 미체결 상태로 유지되며 사이클은 중단하지 않습니다.",
        "action": "docker exec mhs-live-daemon uv run python -m src.cli.main live status",
    },
    "ledger_reconcile_mismatch": {
        "title": "페이퍼 원장 현금 불일치",
        "severity_badge": "🚨 긴급",
        "severity_label": "CRITICAL",
        "header_color": "#dc2626",
        "bg_color": "#fef2f2",
        "impact": "페이퍼 사이클 현금이 기록과 대조되지 않습니다. 체결·펀딩·수수료 기록 누락이 의심됩니다.",
        "action": "docker exec mhs-live-daemon uv run python -m src.cli.main live status\ndocker logs --tail 200 mhs-live-daemon",
    },
    "order_journal_regressed": {
        "title": "주문 저널 역행",
        "severity_badge": "🚨 긴급",
        "severity_label": "CRITICAL",
        "header_color": "#dc2626",
        "bg_color": "#fef2f2",
        "impact": "주문 저널의 마지막 체결 번호가 원장 반영 번호보다 작습니다(유실·잘림). 이후 체결이 원장에 반영되지 않으므로 사이클을 중단합니다.",
        "action": "docker exec mhs-live-daemon ls -la /app/data/state\ndocker logs --tail 200 mhs-live-daemon",
    },
    "tax_ledger_corrupt": {
        "title": "세금 원장 손상",
        "severity_badge": "🚨 긴급",
        "severity_label": "CRITICAL",
        "header_color": "#dc2626",
        "bg_color": "#fef2f2",
        "impact": "세금 원장 파일을 읽을 수 없어 정산 기록이 중단됐습니다. 자동으로 초기화하지 않습니다.",
        "action": "docker exec mhs-live-daemon ls -la /app/data/state/tax_ledger\ndocker logs --tail 200 mhs-live-daemon",
    },
    "tax_income_gap": {
        "title": "거래소 소득 기록 공백",
        "severity_badge": "🚨 긴급",
        "severity_label": "CRITICAL",
        "header_color": "#dc2626",
        "bg_color": "#fef2f2",
        "impact": "복구 불가한 거래소 소득 기록 공백이 발생했습니다. 세금 집계가 불완전합니다.",
        "action": "docker logs --tail 200 mhs-live-daemon\ndocker exec mhs-live-daemon uv run python -m src.cli.main live tax-collect",
    },
    "tax_genesis_not_flat": {
        "title": "세금 원장 기준시점 포지션 보유",
        "severity_badge": "🚨 긴급",
        "severity_label": "CRITICAL",
        "header_color": "#dc2626",
        "bg_color": "#fef2f2",
        "impact": "세금 원장 수집이 포지션 보유 상태에서 시작되어 이 원장의 연간 집계는 완결성을 증명할 수 없습니다.",
        "action": "docker logs --tail 200 mhs-live-daemon\ndocker exec mhs-live-daemon cat /app/data/state/tax_ledger/<testnet|mainnet>/watermark.json",
    },
    "daemon_unresponsive": {
        "title": "라이브 데몬 무응답",
        "severity_badge": "🚨 긴급",
        "severity_label": "CRITICAL",
        "header_color": "#dc2626",
        "bg_color": "#fef2f2",
        "impact": "데몬 하트비트가 기준 시간을 초과해 갱신되지 않았습니다. 프로세스 정지·교착이 의심됩니다.",
        "action": "docker ps --filter name=mhs-live-daemon\ndocker logs --tail 200 mhs-live-daemon",
    },
    "daemon_stage_overrun": {
        "title": "데몬 단계 기한 초과",
        "severity_badge": "🚨 긴급",
        "severity_label": "CRITICAL",
        "header_color": "#dc2626",
        "bg_color": "#fef2f2",
        "impact": "데몬 단계가 예상 기한을 초과했습니다. 소켓 교착·장시간 블로킹이 의심됩니다.",
        "action": "docker logs --tail 200 mhs-live-daemon\ndocker exec mhs-live-daemon uv run python -m src.cli.main live status",
    },
    "daemon_container_down": {
        "title": "데몬 컨테이너 중단",
        "severity_badge": "🚨 긴급",
        "severity_label": "CRITICAL",
        "header_color": "#dc2626",
        "bg_color": "#fef2f2",
        "impact": "데몬 컨테이너가 실행 중이 아니거나 재시작 중·OOM 종료 상태입니다.",
        "action": "docker ps --filter name=mhs-live-daemon\ndocker logs --tail 200 mhs-live-daemon",
    },
    "daemon_liveness_recovered": {
        "title": "데몬 상태 복구",
        "severity_badge": "🔔 알림",
        "severity_label": "NOTICE",
        "header_color": "#2563eb",
        "bg_color": "#eff6ff",
        "impact": "라이브니스 점검이 전부 다시 통과했습니다. 데몬이 정상 동작 중입니다.",
        "action": "docker exec mhs-live-daemon uv run python -m src.cli.main live status",
    },
    "alert_outbox_overflow": {
        "title": "알림 아웃박스 용량 초과",
        "severity_badge": "🚨 긴급",
        "severity_label": "CRITICAL",
        "header_color": "#dc2626",
        "bg_color": "#fef2f2",
        "impact": "알림 아웃박스가 용량 상한에 도달했습니다. 오래된 완료 기록을 정리하고 알림 채널 상태를 확인하세요.",
        "action": "docker logs --tail 200 mhs-live-daemon",
    },
    "order_recovery_unresolved": {
        "title": "미해결 자체 주문으로 종목 동결",
        "severity_badge": "⚠️ 주의",
        "severity_label": "WARNING",
        "header_color": "#d97706",
        "bg_color": "#fffbeb",
        "impact": "취소 확인이 되지 않은 자체 주문이 거래소에 남아 해당 종목의 모든 주문을 이번 사이클에서 보류했습니다. 주문이 종결되면 다음 사이클에 자동으로 해제되며, 같은 미해결 구간에는 다시 알리지 않습니다.",
        "action": "docker exec mhs-live-daemon uv run python -m src.cli.main live status\ndocker logs --tail 200 mhs-live-daemon",
    },
    "cycle_degraded": {
        "title": "디리스크 모드 축소 집행",
        "severity_badge": "🚨 긴급",
        "severity_label": "CRITICAL",
        "header_color": "#dc2626",
        "bg_color": "#fef2f2",
        "impact": "계좌 상태를 신뢰할 수 없어 포지션 축소 주문만 집행했습니다. 신규 위험은 운영자가 원장을 재동기화할 때까지 차단됩니다.",
        "action": "docker exec mhs-live-daemon uv run python -m src.cli.main live ledger-resync\ndocker exec mhs-live-daemon uv run python -m src.cli.main live ledger-resync --apply",
    },
    "venue_force_close_adopted": {
        "title": "거래소 강제청산 자동 반영",
        "severity_badge": "⚠️ 주의",
        "severity_label": "WARNING",
        "header_color": "#d97706",
        "bg_color": "#fffbeb",
        "impact": "거래소 강제청산/ADL 체결을 원장에 자동 반영했습니다. 정상 리밸런스로 헤지가 복원됩니다.",
        "action": "docker exec mhs-live-daemon uv run python -m src.cli.main live status",
    },
    "short_guard_triggered": {
        "title": "공매도 비상 손절 발동",
        "severity_badge": "⚠️ 주의",
        "severity_label": "WARNING",
        "header_color": "#d97706",
        "bg_color": "#fffbeb",
        "impact": "공매도 한 종목의 손실이 계좌 손실 한도에 도달해 가상 청산을 원장에 반영했습니다. 신호가 유지되면 이번 리밸런스에서 다시 진입할 수 있습니다.",
        "action": "docker exec mhs-live-daemon uv run python -m src.cli.main live status",
    },
    "short_guard_plan_stale": {
        "title": "공매도 비상 손절 기준 누락",
        "severity_badge": "⚠️ 주의",
        "severity_label": "WARNING",
        "header_color": "#d97706",
        "bg_color": "#fffbeb",
        "impact": "직전 사이클의 손절 기준이 저장되지 않아 지난 하루의 발동 여부를 판정하지 못했습니다. 이번 사이클이 끝나면 새 기준이 저장됩니다.",
        "action": "docker logs --tail 200 mhs-live-daemon",
    },
    "ledger_resynced": {
        "title": "원장 재동기화 완료",
        "severity_badge": "🔔 알림",
        "severity_label": "NOTICE",
        "header_color": "#2563eb",
        "bg_color": "#eff6ff",
        "impact": "운영자 재동기화로 원장이 거래소 스냅샷과 일치하며 신규 위험 차단이 해제되었습니다.",
        "action": "docker exec mhs-live-daemon uv run python -m src.cli.main live status",
    },
}


UNREGISTERED_EVENT_INFO: dict[str, str] = {
    "title": "미등록 이벤트",
    "severity_badge": "🚨 긴급",
    "severity_label": "CRITICAL",
    "header_color": "#dc2626",
    "bg_color": "#fef2f2",
    "impact": "등록되지 않은 알림 이벤트가 발생했습니다. 템플릿 등록이 필요합니다.",
    "action": "uv run python -m src.cli.main live status",
}


def _format_timestamp(ts: pd.Timestamp | None) -> tuple[str, str, str]:
    """Return (kst_str, utc_str, iso_str) for given timestamp."""
    if ts is None:
        return "N/A", "N/A", ""
    try:
        t = pd.Timestamp(ts)
        t_utc = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
        utc_str = t_utc.strftime("%Y-%m-%d %H:%M:%S UTC")
        kst_str = t_utc.tz_convert("Asia/Seoul").strftime("%Y-%m-%d %H:%M:%S KST")
        return kst_str, utc_str, t_utc.isoformat()
    except Exception:
        s = str(ts)
        return s, s, s


def send_email_alert(
    *,
    gmail_user: str | None,
    gmail_app_password: str | None,
    event: str,
    detail: str,
    decision_time: pd.Timestamp | None,
    now: pd.Timestamp,
) -> bool:
    """Send a short plain-text alert card; returns False (never raises) on missing creds or SMTP failure."""
    if not gmail_user or not gmail_app_password:
        return False
    try:
        info = EVENT_INFO.get(event, {**UNREGISTERED_EVENT_INFO, "title": event})
        subject, body = format_email_card(info, event=event, detail=detail, decision_time=decision_time, now=now)

        msg = EmailMessage()
        msg["From"] = gmail_user
        msg["To"] = gmail_user
        msg["Subject"] = subject
        msg.set_content(body)

        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=ALERT_EMAIL_TIMEOUT_S) as smtp:
            smtp.starttls()
            smtp.login(gmail_user, gmail_app_password)
            smtp.send_message(msg)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("[SYS] alert email failed event=%s error=%s", event, exc)
        return False


def format_email_card(
    info: dict[str, str],
    *,
    event: str,
    detail: str,
    decision_time: pd.Timestamp | None,
    now: pd.Timestamp,
) -> tuple[str, str]:
    """Return (subject, body) of the operator mail: at most five bullet lines, raw evidence stays on the host.

    The mail only tells what failed and where to look; the fix is delegated to an AI session that reads
    the host logs, so no log tails, HTML or canned command blocks are embedded.
    """
    now_kst, _, _ = _format_timestamp(now)
    dt_kst, _, _ = _format_timestamp(decision_time)
    tag = EMAIL_SUBJECT_TAGS.get(str(info["severity_label"]), EMAIL_SUBJECT_TAGS["CRITICAL"])
    subject = f"[crypto][{tag}] {info['title']} ({event})"
    lines = [
        f"• 무엇: {info['title']} ({event})",
        f"• 언제: {now_kst}" + (f" (결정 시각 {dt_kst})" if decision_time is not None else ""),
        f"• 원인: {detail or '(상세 없음)'}",
        f"• 증거: {EMAIL_EVIDENCE_HINT}",
    ]
    return subject, "\n".join(lines)


def dispatch_alert(
    settings: Any,
    *,
    event: str,
    detail: str,
    decision_time: pd.Timestamp | None,
    dedupe_key: str,
    now: pd.Timestamp,
) -> bool:
    """Enqueue durably, then make one immediate delivery attempt.

    The only function production code may call to raise an operator alert. Returns the outbox
    acceptance result (durable hand-off), not transport success: an alert that failed its first
    send is still retried by later drains. Never raises.
    """
    from src.live.alert_outbox import AlertOutbox, resolve_outbox_path

    if getattr(settings, "daemon_role", "primary") == "follower" and getattr(settings, "record_run_id", None):
        run_tag = str(settings.record_run_id)
        detail = f"[{run_tag}] {detail}"
        dedupe_key = f"{run_tag}:{dedupe_key}"
    try:
        outbox = AlertOutbox.from_settings(resolve_outbox_path(settings), settings)
        accepted = outbox.enqueue(
            event=event,
            detail=detail,
            decision_time=decision_time,
            dedupe_key=dedupe_key,
            channels=_configured_channels(settings),
            now=now,
        )
        if not accepted:
            return False
        try:
            outbox.drain(lambda record, channel: _deliver_record(settings, record, channel, now), now=now, blocking=True)
        except Exception:  # noqa: BLE001
            logger.exception("[SYS] alert immediate drain failed event=%s", event)
        return True
    except Exception:  # noqa: BLE001
        logger.exception("[SYS] alert dispatch failed event=%s", event)
        return False


def drain_alerts(settings: Any, *, now: pd.Timestamp, blocking: bool = True) -> Any:
    """Retry due alerts using the webhook/email transports configured in ``settings``. Never raises."""
    from src.live.alert_outbox import AlertOutbox, resolve_outbox_path

    try:
        outbox = AlertOutbox.from_settings(resolve_outbox_path(settings), settings)
        return outbox.drain(lambda record, channel: _deliver_record(settings, record, channel, now), now=now, blocking=blocking)
    except Exception:  # noqa: BLE001
        logger.exception("[SYS] alert drain failed")
        from src.live.alert_outbox import DrainReport

        return DrainReport(attempted=0, completed=0, expired=0, pending=0)


_DISCORD_FALLBACK_AGE_S: float = 900.0
_DISCORD_FALLBACK_ATTEMPTS: int = 3


def _configured_channels(settings: Any) -> frozenset[AlertChannel]:

    channels: set[AlertChannel] = set()
    if getattr(settings, "alert_webhook_url", None) or _has_discord_webhooks(settings):
        channels.add("webhook")
    if getattr(settings, "alert_gmail_user", None) and getattr(settings, "alert_gmail_app_password", None) is not None:
        channels.add("email")
    return frozenset(channels)


def _deliver_record(settings: Any, record: Any, channel: str, now: pd.Timestamp) -> bool:
    from src.live.host_alert_contract import (
        AlertTier,
        build_discord_embed,
        discord_route_for_tier,
        send_discord_webhook,
    )

    try:
        if channel == "webhook":
            if _has_discord_webhooks(settings):
                card = _build_crypto_alert_card(event=record.event, detail=record.detail, now=now)
                route = discord_route_for_tier(card.tier)
                url = _discord_config_from_settings(settings).url_for(route)
                label = "Discord + Gmail" if card.tier is AlertTier.P0_EMERGENCY else "Discord 전용"
                res = send_discord_webhook(url, build_discord_embed(card, delivery_label=label), timeout_s=float(ALERT_WEBHOOK_TIMEOUT_S))
                return res.ok
            return bool(
                post_alert(
                    settings.alert_webhook_url,
                    event=record.event,
                    detail=record.detail,
                    decision_time=record.decision_time,
                    now=now,
                )
            )
        if channel == "email":
            if _has_discord_webhooks(settings):
                card = _build_crypto_alert_card(event=record.event, detail=record.detail, now=now)
                if card.tier in (AlertTier.P2_OPS, AlertTier.P3_API):
                    logger.info("[SYS] alert email suppressed event=%s tier=%s", record.event, card.tier.value)
                    return True
                if card.tier is AlertTier.P1_CRITICAL:
                    webhook_pending = "webhook" in getattr(record, "pending_channels", frozenset())
                    if not webhook_pending:
                        logger.info("[SYS] alert email suppressed event=%s tier=P1 reason=discord_delivered", record.event)
                        return True
                    age_s = (pd.Timestamp(now) - pd.Timestamp(record.created_at)).total_seconds()
                    attempts = int(getattr(record, "attempts", 0))
                    if age_s < _DISCORD_FALLBACK_AGE_S and attempts < _DISCORD_FALLBACK_ATTEMPTS:
                        return False
            elif str(record.severity) not in EMAIL_SEVERITIES:
                # Policy-suppressed, not failed: the record stays durable in the outbox and log only.
                logger.info("[SYS] alert email suppressed event=%s severity=%s", record.event, record.severity)
                return True
            password = settings.alert_gmail_app_password
            secret = password.get_secret_value() if password is not None else None
            return bool(
                send_email_alert(
                    gmail_user=settings.alert_gmail_user,
                    gmail_app_password=secret,
                    event=record.event,
                    detail=record.detail,
                    decision_time=record.decision_time,
                    now=now,
                )
            )
        return False
    except Exception:  # noqa: BLE001
        logger.warning("[SYS] alert channel deliver failed event=%s channel=%s", record.event, channel)
        return False
