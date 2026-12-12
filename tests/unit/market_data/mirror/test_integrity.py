from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from src.market_data.mirror import integrity
from src.market_data.mirror.integrity import (
    INTEGRITY_FILE,
    IntegrityFailure,
    clear_integrity_entries,
    quarantined_keys,
    record_integrity_failures,
)

T0 = datetime(2026, 12, 1, tzinfo=UTC)
KEY = "data/futures/um/daily/bookDepth/BTCUSDT/BTCUSDT-bookDepth-2026-11-30.zip"
FAILURE = IntegrityFailure(key=KEY, etag="0" * 32, observed_sha256="a" * 64)


def _ledger(status_dir: Path) -> dict:
    return json.loads((status_dir / INTEGRITY_FILE).read_text(encoding="utf-8"))


def test_quarantine_after_three_runs_over_a_day(tmp_path: Path) -> None:
    status = tmp_path / "status"
    for hours in (0, 12):
        record_integrity_failures(status, [FAILURE], now=T0 + timedelta(hours=hours))
    assert quarantined_keys(status, now=T0 + timedelta(hours=12)) == frozenset()

    record_integrity_failures(status, [FAILURE], now=T0 + timedelta(hours=24))

    assert quarantined_keys(status, now=T0 + timedelta(hours=24)) == frozenset({KEY})


def test_three_runs_inside_a_day_are_not_quarantined(tmp_path: Path) -> None:
    status = tmp_path / "status"
    for hours in (0, 1, 2):
        record_integrity_failures(status, [FAILURE], now=T0 + timedelta(hours=hours))

    assert quarantined_keys(status, now=T0 + timedelta(hours=2)) == frozenset()


def test_changed_sha_resets_entry(tmp_path: Path) -> None:
    status = tmp_path / "status"
    for hours in (0, 12):
        record_integrity_failures(status, [FAILURE], now=T0 + timedelta(hours=hours))
    changed = IntegrityFailure(key=KEY, etag=FAILURE.etag, observed_sha256="b" * 64)

    record_integrity_failures(status, [changed], now=T0 + timedelta(hours=24))

    entry = _ledger(status)[KEY]
    assert entry["runs"] == 1
    assert entry["first_seen"] == (T0 + timedelta(hours=24)).isoformat()
    assert entry["observed_sha256"] == "b" * 64
    assert quarantined_keys(status, now=T0 + timedelta(hours=48)) == frozenset()


def test_same_run_counts_once(tmp_path: Path) -> None:
    status = tmp_path / "status"
    now = T0 + timedelta(hours=5)

    record_integrity_failures(status, [FAILURE, FAILURE], now=now)
    record_integrity_failures(status, [FAILURE], now=now)

    assert _ledger(status)[KEY]["runs"] == 1


def test_verified_quarantined_key_is_cleared(tmp_path: Path) -> None:
    status = tmp_path / "status"
    for hours in (0, 12, 24):
        record_integrity_failures(status, [FAILURE], now=T0 + timedelta(hours=hours))
    assert quarantined_keys(status, now=T0 + timedelta(hours=24)) == frozenset({KEY})

    clear_integrity_entries(status, [KEY])

    assert quarantined_keys(status, now=T0 + timedelta(hours=24)) == frozenset()
    assert KEY not in _ledger(status)


def test_ledger_written_atomically(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    status = tmp_path / "status"
    record_integrity_failures(status, [FAILURE], now=T0)
    before = (status / INTEGRITY_FILE).read_text(encoding="utf-8")

    def _interrupted(src: object, dst: object) -> None:
        raise OSError("simulated crash before rename")

    monkeypatch.setattr(integrity.os, "replace", _interrupted)
    with pytest.raises(OSError, match="simulated crash"):
        record_integrity_failures(status, [FAILURE], now=T0 + timedelta(hours=1))

    assert (status / INTEGRITY_FILE).read_text(encoding="utf-8") == before
    assert not (status / f"{INTEGRITY_FILE}.tmp").exists()


@pytest.mark.parametrize("text", ["{not json", "[1, 2]"])
def test_malformed_ledger_fails_closed(tmp_path: Path, text: str) -> None:
    status = tmp_path / "status"
    status.mkdir()
    (status / INTEGRITY_FILE).write_text(text, encoding="utf-8")

    with pytest.raises(integrity.DataIntegrityError):
        quarantined_keys(status, now=T0)
