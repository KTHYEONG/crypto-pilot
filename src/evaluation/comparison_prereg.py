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
from typing import Final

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
# A run FAILs when its test value falls below the alpha quantile, so a smaller alpha is more lenient.
# Each extra registration is another chance to pass: alpha may never drop below the floor, and looks are capped.
COMPARISON_MIN_ALPHA: Final[float] = 0.05
COMPARISON_MAX_LOOKS: Final[int] = 2
_PAYLOAD_KEYS = frozenset({
    "name", "strategy_id", "criteria", "baseline_definition_digest", "candidate_definition_digest",
    "allowed_policy_diff", "baseline_policy", "candidate_policy", "candidate_model_prefix",
    "split", "test_end", "registered_at",
})


def _validate_digests(baseline: str, candidate: str) -> None:
    for label, value in (("baseline_definition_digest", baseline), ("candidate_definition_digest", candidate)):
        if not isinstance(value, str) or not _HEX64_RE.fullmatch(value):
            raise DataIntegrityError(f"comparison prereg {label} must be hex64")
    if candidate == baseline:
        raise DataIntegrityError("comparison prereg candidate digest must differ from baseline")


def _validate_policy_pins(
    allowed_policy_diff: tuple[str, ...], baseline_policy: Mapping[str, object], candidate_policy: Mapping[str, object],
) -> None:
    allowed = allowed_policy_diff
    if not all(isinstance(key, str) and key for key in allowed) or list(allowed) != sorted(set(allowed)):
        raise DataIntegrityError("comparison prereg allowed_policy_diff must be sorted unique non-empty strings")
    for label, pinned in (("baseline_policy", baseline_policy), ("candidate_policy", candidate_policy)):
        if not isinstance(pinned, Mapping) or set(pinned) != set(allowed):
            raise DataIntegrityError(f"comparison prereg {label} must pin exactly the allowed_policy_diff keys")
        for pinned_value in pinned.values():
            if isinstance(pinned_value, bool) or not isinstance(pinned_value, (int, float, str)):
                raise DataIntegrityError(f"comparison prereg {label} values must be numbers or strings")


def _validate_model_prefix(prefix: tuple[tuple[str, str], ...]) -> None:
    if not isinstance(prefix, tuple) or not all(
        isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str) and item[0]
        and isinstance(item[1], str) and _HEX64_RE.fullmatch(item[1])
        for item in prefix
    ) or [item[0] for item in prefix] != sorted({item[0] for item in prefix}):
        raise DataIntegrityError("comparison prereg candidate_model_prefix must be sorted unique (boundary, sha256) pairs")


@dataclass(frozen=True, slots=True)
class ComparisonPrereg:
    name: str
    strategy_id: str
    criteria: ComparisonCriteria
    baseline_definition_digest: str
    candidate_definition_digest: str
    allowed_policy_diff: tuple[str, ...]
    baseline_policy: Mapping[str, object]
    candidate_policy: Mapping[str, object]
    candidate_model_prefix: tuple[tuple[str, str], ...]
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
        _validate_digests(self.baseline_definition_digest, self.candidate_definition_digest)
        _validate_policy_pins(self.allowed_policy_diff, self.baseline_policy, self.candidate_policy)
        _validate_model_prefix(self.candidate_model_prefix)
        if self.criteria.alpha < COMPARISON_MIN_ALPHA:
            raise DataIntegrityError(f"comparison prereg alpha must be >= {COMPARISON_MIN_ALPHA} (smaller alpha is more lenient)")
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
            "baseline_definition_digest": self.baseline_definition_digest,
            "candidate_definition_digest": self.candidate_definition_digest,
            "allowed_policy_diff": list(self.allowed_policy_diff),
            "baseline_policy": dict(self.baseline_policy),
            "candidate_policy": dict(self.candidate_policy),
            "candidate_model_prefix": [list(item) for item in self.candidate_model_prefix],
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
        baseline_definition_digest=raw["baseline_definition_digest"],
        candidate_definition_digest=raw["candidate_definition_digest"],
        allowed_policy_diff=tuple(allowed),
        baseline_policy=raw["baseline_policy"],
        candidate_policy=raw["candidate_policy"],
        candidate_model_prefix=_parse_model_prefix(raw["candidate_model_prefix"]),
        split=_parse_utc(raw["split"], "split"),
        test_end=_parse_utc(raw["test_end"], "test_end"),
        registered_at=_parse_utc(raw["registered_at"], "registered_at"),
    )


def assert_prereg_fresh(prereg: ComparisonPrereg, *, root: Path | None = None) -> None:
    for row in read_holdout_looks(prereg.strategy_id, root=root):
        if row.get("definition_digest") != prereg.candidate_definition_digest:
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
        if row.get("definition_digest") != prereg.candidate_definition_digest:
            if not after:
                raise DataIntegrityError(
                    "comparison prereg unusable: another signal observed the test window before registration"
                )
            continue
        if after and start <= prereg.split and end >= prereg.test_end:
            covered = True
    if not covered:
        raise DataIntegrityError("comparison prereg unproven: no journaled candidate look of the test window after registration")


def _parse_model_prefix(raw: object) -> tuple[tuple[str, str], ...]:
    if not isinstance(raw, list) or not all(isinstance(item, list) and len(item) == 2 for item in raw):
        raise DataIntegrityError("comparison prereg candidate_model_prefix must be a list of [boundary, sha256] pairs")
    return tuple((item[0], item[1]) for item in raw)


def _family_looks(prereg: ComparisonPrereg, *, root: Path | None) -> int:
    directory = comparison_prereg_path(prereg.name, root=root).parent
    if not directory.is_dir():
        return 0
    return sum(
        1 for sibling in sorted(directory.glob("*.json"))
        if (record := load_comparison_prereg(sibling)).strategy_id == prereg.strategy_id
        and record.candidate_definition_digest == prereg.candidate_definition_digest
    )


def _assert_family_looks(prereg: ComparisonPrereg, *, root: Path | None, pending: bool) -> None:
    looks = _family_looks(prereg, root=root) + (1 if pending else 0)
    if looks > COMPARISON_MAX_LOOKS:
        raise DataIntegrityError(
            f"comparison look budget exceeded: {looks} > {COMPARISON_MAX_LOOKS} registrations "
            f"for candidate definition {prereg.candidate_definition_digest[:12]}"
        )


def register_comparison(prereg: ComparisonPrereg, *, root: Path | None = None) -> Path:
    _assert_family_looks(prereg, root=root, pending=True)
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
    for side, run in (("baseline", baseline), ("candidate", candidate)):
        if run.definition_digest is None:
            raise DataIntegrityError(f"{side} account run predates definition digests; replay it")
    if (baseline.definition_digest, candidate.definition_digest) != (
        prereg.baseline_definition_digest, prereg.candidate_definition_digest,
    ):
        raise DataIntegrityError("compare runs do not match the preregistered definition digests")
    for side, run, pinned in (("baseline", baseline, prereg.baseline_policy), ("candidate", candidate, prereg.candidate_policy)):
        for key, value in pinned.items():
            if run.policy.get(key) != value:
                raise DataIntegrityError(f"{side} policy {key} differs from the preregistered value")
    if min(baseline.evaluation_end, candidate.evaluation_end) < prereg.test_end:
        raise DataIntegrityError("compare runs end before the preregistered test_end")
    assert_prereg_fresh(prereg, root=root)
    if require_post_registration_look:
        _assert_family_looks(prereg, root=root, pending=False)
        _assert_observed_after_registration(prereg, root=root)
    result = compare_runs(
        baseline, candidate, prereg.criteria,
        split=prereg.split, test_end=prereg.test_end, allowed_policy_diff=frozenset(prereg.allowed_policy_diff),
    )
    return prereg, replace(result, prereg_digest=prereg.digest)
