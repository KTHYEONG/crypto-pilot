"""Ledger of upstream objects whose downloaded bytes fail the upstream checksum across build runs."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Final

from src.common.errors import DataIntegrityError

QUARANTINE_MIN_RUNS: Final[int] = 3
QUARANTINE_MIN_SPAN: Final[timedelta] = timedelta(hours=24)
INTEGRITY_FILE: Final[str] = "upstream_integrity.json"


@dataclass(frozen=True, slots=True)
class IntegrityFailure:
    key: str
    etag: str
    observed_sha256: str


@dataclass(frozen=True, slots=True)
class UpstreamReplaced:
    """Upstream object changed between listing and download; the next build plans the current etag."""

    key: str
    listed_etag: str
    current_etag: str


def _load(status_dir: Path) -> dict[str, dict[str, Any]]:
    path = status_dir / INTEGRITY_FILE
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DataIntegrityError(f"malformed integrity ledger {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise DataIntegrityError(f"malformed integrity ledger {path}: not an object")
    return payload


def _store(status_dir: Path, ledger: dict[str, dict[str, Any]]) -> None:
    status_dir.mkdir(parents=True, exist_ok=True)
    path = status_dir / INTEGRITY_FILE
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(ledger, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


def record_integrity_failures(status_dir: Path, failures: Sequence[IntegrityFailure], *, now: datetime) -> None:
    """Count each failing key once per build run; a changed etag or observed sha restarts its entry.

    A build run is identified by its ``now`` instant, so repeated failures of one key within a run count once.
    """
    if not failures:
        return
    ledger = _load(status_dir)
    stamp = now.isoformat()
    for failure in failures:
        entry = ledger.get(failure.key)
        if entry is not None and entry["etag"] == failure.etag and entry["observed_sha256"] == failure.observed_sha256:
            if entry["last_seen"] == stamp:
                continue
            entry["runs"] = int(entry["runs"]) + 1
            entry["last_seen"] = stamp
        else:
            ledger[failure.key] = {
                "etag": failure.etag,
                "observed_sha256": failure.observed_sha256,
                "first_seen": stamp,
                "last_seen": stamp,
                "runs": 1,
            }
    _store(status_dir, ledger)


def clear_integrity_entries(status_dir: Path, keys: Iterable[str]) -> None:
    ledger = _load(status_dir)
    changed = False
    for key in keys:
        if ledger.pop(key, None) is not None:
            changed = True
    if changed:
        _store(status_dir, ledger)


def quarantined_entries(status_dir: Path, *, now: datetime) -> dict[str, dict[str, Any]]:
    """Quarantined keys with ``first_seen`` and ``runs``, sorted by key.

    A key is quarantined once it failed in at least ``QUARANTINE_MIN_RUNS`` runs and ``now`` is at least
    ``QUARANTINE_MIN_SPAN`` past its first failure.
    """
    quarantined: dict[str, dict[str, Any]] = {}
    for key, entry in _load(status_dir).items():
        first_seen = str(entry["first_seen"])
        span = now - datetime.fromisoformat(first_seen)
        if int(entry["runs"]) >= QUARANTINE_MIN_RUNS and span >= QUARANTINE_MIN_SPAN:
            quarantined[key] = {"first_seen": first_seen, "runs": int(entry["runs"])}
    return dict(sorted(quarantined.items()))


def quarantined_keys(status_dir: Path, *, now: datetime) -> frozenset[str]:
    return frozenset(quarantined_entries(status_dir, now=now))
