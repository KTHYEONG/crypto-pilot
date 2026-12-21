"""Preregistered baseline vs candidate comparison: criteria fixed before the candidate observes the test window."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import pandas as pd

from src.common.errors import DataIntegrityError
from src.evaluation.compare import (
    AccountRun,
    ComparisonCriteria,
    ComparisonResult,
    compare_runs,
    comparison_criteria_from_mapping,
)
from src.evaluation.holdout import read_holdout_looks
from src.strategy.store import strategy_store_root

COMPARISON_PREREG_RELDIR = Path("crypto-pilot/research/comparisons")
_NAME_RE = re.compile(r"[a-z0-9_-]+")
_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_PAYLOAD_KEYS = frozenset({
    "name", "strategy_id", "criteria", "baseline_signal_digest", "candidate_signal_digest",
    "allowed_policy_diff", "baseline_policy", "candidate_policy", "split", "test_end", "registered_at",
})


@dataclass(frozen=True, slots=True)
class ComparisonPrereg:
    name: str
    strategy_id: str
    criteria: ComparisonCriteria
    baseline_signal_digest: str
    candidate_signal_digest: str
    allowed_policy_diff: tuple[str, ...]
    baseline_policy: Mapping[str, object]
    candidate_policy: Mapping[str, object]
    split: pd.Timestamp
    test_end: pd.Timestamp
    registered_at: pd.Timestamp

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _NAME_RE.fullmatch(self.name):
            raise DataIntegrityError("comparison prereg name must match [a-z0-9_-]+")
        if not isinstance(self.strategy_id, str) or not self.strategy_id:
            raise DataIntegrityError("comparison prereg strategy_id must be a non-empty string")
        from src.strategy.targets import resolve_strategy_id  # noqa: PLC0415

        if resolve_strategy_id(self.strategy_id) != self.strategy_id:
            raise DataIntegrityError("comparison prereg strategy_id must be the canonical strategy id")
        if not isinstance(self.criteria, ComparisonCriteria):
            raise DataIntegrityError("comparison prereg criteria must be ComparisonCriteria")
        for label, value in (
            ("baseline_signal_digest", self.baseline_signal_digest),
            ("candidate_signal_digest", self.candidate_signal_digest),
        ):
            if not isinstance(value, str) or not _HEX64_RE.fullmatch(value):
                raise DataIntegrityError(f"comparison prereg {label} must be hex64")
        if self.candidate_signal_digest == self.baseline_signal_digest:
            raise DataIntegrityError("comparison prereg candidate digest must differ from baseline")
        allowed = self.allowed_policy_diff
        if not all(isinstance(key, str) and key for key in allowed) or list(allowed) != sorted(set(allowed)):
            raise DataIntegrityError("comparison prereg allowed_policy_diff must be sorted unique non-empty strings")
        for label in ("baseline_policy", "candidate_policy"):
            pinned = getattr(self, label)
            if not isinstance(pinned, Mapping) or set(pinned) != set(allowed):
                raise DataIntegrityError(f"comparison prereg {label} must pin exactly the allowed_policy_diff keys")
            for pinned_value in pinned.values():
                if isinstance(pinned_value, bool) or not isinstance(pinned_value, (int, float, str)):
                    raise DataIntegrityError(f"comparison prereg {label} values must be numbers or strings")
        _utc(self.split, "split")
        _utc(self.test_end, "test_end")
        _utc(self.registered_at, "registered_at")
        if not self.split < self.test_end:
            raise DataIntegrityError("comparison prereg test_end must be after split")

    @property
    def digest(self) -> str:
        raw = json.dumps(self.to_payload(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def to_payload(self) -> dict[str, object]:
        return {
            "name": self.name,
            "strategy_id": self.strategy_id,
            "criteria": asdict(self.criteria),
            "baseline_signal_digest": self.baseline_signal_digest,
            "candidate_signal_digest": self.candidate_signal_digest,
            "allowed_policy_diff": list(self.allowed_policy_diff),
            "baseline_policy": dict(self.baseline_policy),
            "candidate_policy": dict(self.candidate_policy),
            "split": self.split.isoformat(),
            "test_end": self.test_end.isoformat(),
            "registered_at": self.registered_at.isoformat(),
        }


def _utc(value: object, label: str) -> pd.Timestamp:
    if not isinstance(value, pd.Timestamp) or pd.isna(value):
        raise DataIntegrityError(f"comparison prereg {label} must be a valid timestamp")
    if value.tzinfo is None or value.utcoffset() is None or value.utcoffset().total_seconds() != 0:
        raise DataIntegrityError(f"comparison prereg {label} must be timezone-aware UTC")
    return value


def _parse_utc(value: object, label: str) -> pd.Timestamp:
    if not isinstance(value, str):
        raise DataIntegrityError(f"comparison prereg {label} must be an ISO timestamp string")
    try:
        return _utc(pd.Timestamp(value), label)
    except ValueError as exc:
        raise DataIntegrityError(f"comparison prereg {label} must be an ISO timestamp string") from exc


def comparison_prereg_path(name: str, *, root: Path | None = None) -> Path:
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise DataIntegrityError("comparison prereg name must match [a-z0-9_-]+")
    base = strategy_store_root() if root is None else Path(root)
    return base / COMPARISON_PREREG_RELDIR / f"{name}.json"


def load_comparison_prereg(path: Path) -> ComparisonPrereg:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DataIntegrityError(f"comparison prereg unreadable: {path}: {exc}") from exc
    if not isinstance(raw, dict) or set(raw) != _PAYLOAD_KEYS:
        raise DataIntegrityError("comparison prereg keys mismatch")
    allowed = raw["allowed_policy_diff"]
    if not isinstance(allowed, list):
        raise DataIntegrityError("comparison prereg allowed_policy_diff must be a list")
    return ComparisonPrereg(
        name=raw["name"],
        strategy_id=raw["strategy_id"],
        criteria=comparison_criteria_from_mapping(raw["criteria"]),
        baseline_signal_digest=raw["baseline_signal_digest"],
        candidate_signal_digest=raw["candidate_signal_digest"],
        allowed_policy_diff=tuple(allowed),
        baseline_policy=raw["baseline_policy"],
        candidate_policy=raw["candidate_policy"],
        split=_parse_utc(raw["split"], "split"),
        test_end=_parse_utc(raw["test_end"], "test_end"),
        registered_at=_parse_utc(raw["registered_at"], "registered_at"),
    )


def assert_prereg_fresh(prereg: ComparisonPrereg, *, root: Path | None = None) -> None:
    for row in read_holdout_looks(prereg.strategy_id, root=root):
        if row.get("signal_digest") != prereg.candidate_signal_digest:
            continue
        window_end = pd.Timestamp(str(row["window_end"]))
        if window_end <= prereg.split:
            continue
        recorded_raw = row.get("recorded_at")
        if not isinstance(recorded_raw, str) or not recorded_raw:
            raise DataIntegrityError("comparison prereg freshness unprovable: holdout look lacks recorded_at")
        recorded_at = _parse_utc(recorded_raw, "recorded_at")
        if recorded_at <= prereg.registered_at:
            raise DataIntegrityError(
                "comparison prereg is stale: candidate observed the test window before registration "
                f"({recorded_at.isoformat()})"
            )


def _assert_observed_after_registration(prereg: ComparisonPrereg, *, root: Path | None) -> None:
    covered = False
    for row in read_holdout_looks(prereg.strategy_id, root=root):
        start = pd.Timestamp(str(row["window_start"]))
        end = pd.Timestamp(str(row["window_end"]))
        if not (start < prereg.test_end and prereg.split < end):
            continue
        recorded_raw = row.get("recorded_at")
        if not isinstance(recorded_raw, str) or not recorded_raw:
            raise DataIntegrityError("comparison prereg freshness unprovable: holdout look lacks recorded_at")
        after = _parse_utc(recorded_raw, "recorded_at") > prereg.registered_at
        if row.get("signal_digest") != prereg.candidate_signal_digest:
            if not after:
                raise DataIntegrityError(
                    "comparison prereg unusable: another signal observed the test window before registration"
                )
            continue
        if after and start <= prereg.split and end >= prereg.test_end:
            covered = True
    if not covered:
        raise DataIntegrityError("comparison prereg unproven: no journaled candidate look of the test window after registration")


def register_comparison(prereg: ComparisonPrereg, *, root: Path | None = None) -> Path:
    path = comparison_prereg_path(prereg.name, root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{prereg.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(prereg.to_payload(), indent=2, sort_keys=True) + "\n")
        try:
            os.link(tmp, path)
        except FileExistsError as exc:
            raise DataIntegrityError(f"comparison prereg already registered: {prereg.name}") from exc
    finally:
        tmp.unlink(missing_ok=True)
    try:
        assert_prereg_fresh(prereg, root=root)
    except DataIntegrityError:
        path.unlink()
        raise
    return path


def compare_with_prereg(
    prereg_path: Path,
    baseline: AccountRun,
    candidate: AccountRun,
    *,
    root: Path | None = None,
    require_post_registration_look: bool = False,
) -> tuple[ComparisonPrereg, ComparisonResult]:
    """Run the preregistered comparison; raise DataIntegrityError unless the record is the in-store, fresh,
    matching registration for both runs."""
    prereg = load_comparison_prereg(prereg_path)
    expected = comparison_prereg_path(prereg.name, root=root)
    if Path(prereg_path).resolve() != expected.resolve():
        raise DataIntegrityError(f"comparison prereg must be the registered store record: {expected}")
    from src.strategy.targets import resolve_strategy_id  # noqa: PLC0415

    family = resolve_strategy_id(prereg.strategy_id)
    if {resolve_strategy_id(baseline.strategy_id), resolve_strategy_id(candidate.strategy_id)} != {family}:
        raise DataIntegrityError("compare runs do not belong to the preregistered strategy")
    if (baseline.signal_digest, candidate.signal_digest) != (prereg.baseline_signal_digest, prereg.candidate_signal_digest):
        raise DataIntegrityError("compare runs do not match the preregistered signal digests")
    for side, run, pinned in (("baseline", baseline, prereg.baseline_policy), ("candidate", candidate, prereg.candidate_policy)):
        for key, value in pinned.items():
            if run.policy.get(key) != value:
                raise DataIntegrityError(f"{side} policy {key} differs from the preregistered value")
    if min(baseline.evaluation_end, candidate.evaluation_end) < prereg.test_end:
        raise DataIntegrityError("compare runs end before the preregistered test_end")
    assert_prereg_fresh(prereg, root=root)
    if require_post_registration_look:
        _assert_observed_after_registration(prereg, root=root)
    result = compare_runs(
        baseline, candidate, prereg.criteria,
        split=prereg.split, test_end=prereg.test_end, allowed_policy_diff=frozenset(prereg.allowed_policy_diff),
    )
    return prereg, replace(result, prereg_digest=prereg.digest)
