"""Immutable strategy release record: the ACCEPT verdict that gates real money.

Data only: live loads releases through this module without importing
``src.evaluation`` (layer contract). Evaluation digests are opaque strings here.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import pandas as pd

from src.common.errors import DataIntegrityError
from src.core.params import ACCOUNT_MEAN_HAIRCUT
from src.strategy.store import ml_tilt_values, releases_dir_of, releases_root

if TYPE_CHECKING:
    from src.strategy.store import MlTiltValues
    from src.strategy.targets import StrategySpec

RELEASES_DIRNAME = "releases"
ML_TILT_PREREG_VERDICT_RELPATH: Final = Path("crypto-pilot/research/ml_tilt/verdict.json")


@dataclass(frozen=True, slots=True)
class EvaluationCriteria:
    min_discovery_days: int = 730
    dsr_min: float = 0.95
    growth_lcb_alpha: float = 0.05
    plateau_min_fraction: float = 0.5
    max_top5_funding_dependence: bool = True
    max_participation_p95: float = 0.01
    participation_basis: str = "adv30_median_prior_day"
    max_withdrawn_seat_fraction: float = 0.001
    growth_horizon_years: float = 3.0
    overbet_probe_scale: float = 0.75
    min_holdout_days: int = 60
    holdout_growth_min_quantile: float = 0.05

    def __post_init__(self) -> None:
        if type(self.max_top5_funding_dependence) is not bool:
            raise DataIntegrityError("funding dependence policy must be boolean")
        if self.participation_basis != "adv30_median_prior_day":
            raise DataIntegrityError("participation basis must be adv30_median_prior_day")
        for name in ("min_discovery_days", "min_holdout_days"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 2:
                raise DataIntegrityError(f"{name} must be an integer >= 2")
        for name in ("dsr_min", "growth_lcb_alpha", "plateau_min_fraction", "max_participation_p95",
                     "holdout_growth_min_quantile"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not 0 < value <= 1:
                raise DataIntegrityError(f"{name} must be finite and in (0, 1]")
        fraction = self.max_withdrawn_seat_fraction
        if isinstance(fraction, bool) or not math.isfinite(fraction) or not 0 <= fraction < 0.05:
            raise DataIntegrityError("max_withdrawn_seat_fraction must be finite and in [0, 0.05)")
        horizon = self.growth_horizon_years
        if isinstance(horizon, bool) or not math.isfinite(horizon) or not 1 <= horizon <= 10:
            raise DataIntegrityError("growth_horizon_years must be finite and in [1, 10]")
        probe = self.overbet_probe_scale
        if isinstance(probe, bool) or not math.isfinite(probe) or not 0 < probe < 1:
            raise DataIntegrityError("overbet_probe_scale must be finite and in (0, 1)")


@dataclass(frozen=True, slots=True)
class ImplementationAmendment:
    """Recorded equivalence of a running-code digest change; never a research identity change."""

    from_spec_digest: str
    to_spec_digest: str
    baseline_commit: str
    candidate_commit: str | None
    evidence_sha256: str
    window_start: str
    window_end: str
    decision_rows: int
    max_abs_diff: float
    recorded_at: str

    def __post_init__(self) -> None:
        for name in ("from_spec_digest", "to_spec_digest", "baseline_commit", "evidence_sha256",
                     "window_start", "window_end", "recorded_at"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise DataIntegrityError(f"implementation amendment {name} must be a non-empty string")
        if self.candidate_commit is not None and (not isinstance(self.candidate_commit, str) or not self.candidate_commit):
            raise DataIntegrityError("implementation amendment candidate_commit must be a string or null")
        if self.from_spec_digest == self.to_spec_digest:
            raise DataIntegrityError("implementation amendment must change the spec digest")
        if isinstance(self.decision_rows, bool) or not isinstance(self.decision_rows, int) or self.decision_rows < 0:
            raise DataIntegrityError("implementation amendment decision_rows must be a non-negative integer")
        if isinstance(self.max_abs_diff, bool) or not math.isfinite(self.max_abs_diff) or self.max_abs_diff < 0:
            raise DataIntegrityError("implementation amendment max_abs_diff must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class MlTiltAcceptance:
    """Human-merged evidence that the ML tilt variant may trade mainnet; append-only models at runtime."""

    definition_digest: str
    models: tuple[tuple[str, str], ...]
    unit_bootstrap_sha256: str
    target_capital_usdt: float
    execution_policy: str
    account_run: str
    account_sha256: str
    account_ml_tilt_digest: str
    prereg_verdict_sha256: str
    accepted_at: str
    risk_overlay_digest: str | None
    mean_haircut: float
    comparison_digest: str | None
    comparison_prereg_sha256: str | None

    def __post_init__(self) -> None:
        for name in ("definition_digest", "unit_bootstrap_sha256", "account_sha256",
                     "account_ml_tilt_digest", "prereg_verdict_sha256"):
            _require_hex64(getattr(self, name), name)
        for name in ("risk_overlay_digest", "comparison_digest", "comparison_prereg_sha256"):
            if getattr(self, name) is not None:
                _require_hex64(getattr(self, name), name)
        haircut = self.mean_haircut
        if isinstance(haircut, bool) or not isinstance(haircut, (int, float)) or not 0 <= haircut < 1:
            raise DataIntegrityError("ml tilt acceptance malformed: mean_haircut")
        if (self.comparison_digest is None) != (self.comparison_prereg_sha256 is None):
            raise DataIntegrityError("ml tilt acceptance malformed: comparison fields must be paired")
        beyond_c1 = self.risk_overlay_digest is not None or haircut != ACCOUNT_MEAN_HAIRCUT
        if beyond_c1 and self.comparison_digest is None:
            raise DataIntegrityError("ml tilt acceptance malformed: beyond-C1 book requires comparison evidence")
        if not isinstance(self.models, tuple) or not self.models:
            raise DataIntegrityError("ml tilt acceptance malformed: models")
        boundaries: list[pd.Timestamp] = []
        for boundary, sha in self.models:
            _require_hex64(sha, "models")
            boundaries.append(_utc_timestamp(boundary, "models"))
        if any(later <= earlier for earlier, later in itertools.pairwise(boundaries)):
            raise DataIntegrityError("ml tilt acceptance malformed: models")
        if len({sha for _, sha in self.models}) != len(self.models):
            raise DataIntegrityError("ml tilt acceptance malformed: models")
        capital = self.target_capital_usdt
        if isinstance(capital, bool) or not isinstance(capital, (int, float)) or not math.isfinite(capital) or capital <= 0:
            raise DataIntegrityError("ml tilt acceptance malformed: target_capital_usdt")
        for name in ("execution_policy", "account_run"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise DataIntegrityError(f"ml tilt acceptance malformed: {name}")
        _utc_timestamp(self.accepted_at, "accepted_at")


def _require_hex64(value: Any, field: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise DataIntegrityError(f"ml tilt acceptance malformed: {field}")


def _utc_timestamp(value: Any, field: str) -> pd.Timestamp:
    if not isinstance(value, str) or not value:
        raise DataIntegrityError(f"ml tilt acceptance malformed: {field}")
    try:
        stamp = pd.Timestamp(value)
    except (ValueError, TypeError) as exc:
        raise DataIntegrityError(f"ml tilt acceptance malformed: {field}") from exc
    if stamp.tzinfo is None or stamp.utcoffset() != pd.Timedelta(0):
        raise DataIntegrityError(f"ml tilt acceptance malformed: {field}")
    return stamp


@dataclass(frozen=True, slots=True)
class StrategyRelease:
    strategy_id: str
    legacy_ids: tuple[str, ...]
    spec_digest: str
    sizing: Mapping[str, str | float | None]
    design_data_cutoff: pd.Timestamp
    target_capital_usdt: float
    criteria: EvaluationCriteria
    criteria_digest: str
    evaluation_digest: str | None
    verdict: str | None
    implementation_amendments: tuple[ImplementationAmendment, ...] = ()
    ml_tilt_acceptance: MlTiltAcceptance | None = None


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def criteria_digest(criteria: EvaluationCriteria) -> str:
    payload = {
        "min_discovery_days": criteria.min_discovery_days,
        "dsr_min": criteria.dsr_min,
        "growth_lcb_alpha": criteria.growth_lcb_alpha,
        "plateau_min_fraction": criteria.plateau_min_fraction,
        "max_top5_funding_dependence": criteria.max_top5_funding_dependence,
        "max_participation_p95": criteria.max_participation_p95,
        "participation_basis": criteria.participation_basis,
        "max_withdrawn_seat_fraction": criteria.max_withdrawn_seat_fraction,
        "growth_horizon_years": criteria.growth_horizon_years,
        "overbet_probe_scale": criteria.overbet_probe_scale,
        "min_holdout_days": criteria.min_holdout_days,
        "holdout_growth_min_quantile": criteria.holdout_growth_min_quantile,
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def strategy_spec_payload(spec: StrategySpec, sizing: Mapping[str, str | float | None]) -> dict[str, Any]:
    """The exact payload whose canonical JSON ``strategy_spec_digest`` hashes."""
    from src.core.params import ACCOUNT_EXPOSURE_CAP

    members = [(str(m.name), int(m.sign)) for m in spec.members]
    sized = {str(k): v for k, v in dict(sizing).items()}
    sized.setdefault("exposure_cap", ACCOUNT_EXPOSURE_CAP)
    return {
        "strategy_id": spec.strategy_id,
        "breadth": spec.breadth,
        "members": members,
        "min_rank_symbols": spec.min_rank_symbols,
        "snapshot_hour_utc": spec.snapshot_hour_utc,
        "release_hour_utc": spec.release_hour_utc,
        "entry_hour_utc": spec.entry_hour_utc,
        "design_data_cutoff": pd.Timestamp(spec.design_data_cutoff).tz_convert("UTC").isoformat(),
        "exposure_multiplier": float(spec.exposure_multiplier),
        "name_clip": spec.name_clip,
        "sizing": sized,
        "implementation": {
            name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in ("features.py", "targets.py", "books.py", "universe.py", "sizing.py")
        },
        "shared_parameters": hashlib.sha256((Path(__file__).parent.parent / "core" / "params.py").read_bytes()).hexdigest(),
    }


def strategy_spec_digest(spec: StrategySpec, sizing: Mapping[str, str | float | None]) -> str:
    """Content digest of the strategy definition plus the sizing that trades it."""
    return hashlib.sha256(_canonical_json(strategy_spec_payload(spec, sizing)).encode("utf-8")).hexdigest()


def strategy_signal_digest(spec: StrategySpec) -> str:
    """Content digest of what decides positions at unit exposure: book definition plus signal implementation."""
    from src.strategy.targets import FLOW_MOM_TOP20

    if spec.strategy_id.startswith("flow_mom_top20"):
        strategy_id = FLOW_MOM_TOP20.strategy_id
        name_clip = FLOW_MOM_TOP20.name_clip
    else:
        strategy_id = spec.strategy_id
        name_clip = spec.name_clip
    members = [(str(m.name), int(m.sign)) for m in spec.members]
    payload = {
        "strategy_id": strategy_id,
        "breadth": spec.breadth,
        "members": members,
        "min_rank_symbols": spec.min_rank_symbols,
        "snapshot_hour_utc": spec.snapshot_hour_utc,
        "release_hour_utc": spec.release_hour_utc,
        "entry_hour_utc": spec.entry_hour_utc,
        "design_data_cutoff": pd.Timestamp(spec.design_data_cutoff).tz_convert("UTC").isoformat(),
        "name_clip": name_clip,
        "implementation": {
            name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in ("features.py", "targets.py", "books.py", "universe.py")
        },
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def releases_dir(root: Path | None = None) -> Path:
    """Release ledger directory of the store ``root``, or of the active strategy store when None."""
    if root is None:
        return releases_root()
    return releases_dir_of(Path(root))


def release_path(strategy_id: str, *, root: Path | None = None) -> Path:
    if not isinstance(strategy_id, str) or not strategy_id:
        raise DataIntegrityError("strategy_id must be a non-empty string")
    return releases_dir(root) / f"{strategy_id}.json"


_AMENDMENT_FIELDS = frozenset(field.name for field in fields(ImplementationAmendment))


def _parse_amendment(raw: Any) -> ImplementationAmendment:
    if not isinstance(raw, dict) or set(raw) != _AMENDMENT_FIELDS:
        raise DataIntegrityError("implementation amendment malformed")
    return ImplementationAmendment(**raw)


def _chain_head(base: str, amendments: Sequence[ImplementationAmendment]) -> str:
    """Walk the amendment chain from ``base``; every ``from`` must follow and every ``to`` must be new."""
    current = base
    seen = {base}
    for amendment in amendments:
        if amendment.from_spec_digest != current:
            raise DataIntegrityError("implementation amendment chain broken: from digest does not follow")
        if amendment.to_spec_digest in seen:
            raise DataIntegrityError("implementation amendment chain repeats a digest")
        seen.add(amendment.to_spec_digest)
        current = amendment.to_spec_digest
    return current


def effective_spec_digest(release: StrategyRelease) -> str:
    """The spec digest the running code must match: the last amendment ``to``, else the certified digest."""
    return _chain_head(release.spec_digest, release.implementation_amendments)


_ML_ACCEPTANCE_FIELDS = frozenset(field.name for field in fields(MlTiltAcceptance))


def _parse_ml_tilt_acceptance(raw: Any) -> MlTiltAcceptance | None:
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) != _ML_ACCEPTANCE_FIELDS:
        raise DataIntegrityError("ml tilt acceptance malformed: keys")
    models = raw["models"]
    if not isinstance(models, list) or not all(
        isinstance(pair, list) and len(pair) == 2 and all(isinstance(item, str) for item in pair)
        for pair in models
    ):
        raise DataIntegrityError("ml tilt acceptance malformed: models")
    return MlTiltAcceptance(**{**raw, "models": tuple((pair[0], pair[1]) for pair in models)})


def _parse_criteria(raw: Any) -> EvaluationCriteria:
    if not isinstance(raw, dict):
        raise DataIntegrityError("release criteria must be a mapping")
    if "risk_envelope" in raw or "holdout_drawdown_max_quantile" in raw:
        raise DataIntegrityError("release criteria carries retired key")
    if "max_withdrawn_seat_fraction" not in raw:
        raise DataIntegrityError("release criteria missing max_withdrawn_seat_fraction")
    try:
        return EvaluationCriteria(**raw)
    except (TypeError, ValueError) as exc:
        raise DataIntegrityError(f"release criteria invalid: {exc}") from exc


def load_release(strategy_id: str, *, root: Path | None = None) -> StrategyRelease:
    """Load the committed release record; fails closed on any integrity error."""
    from src.strategy.targets import resolve_strategy_id  # noqa: PLC0415

    canonical = resolve_strategy_id(strategy_id)
    path = release_path(canonical, root=root)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DataIntegrityError(f"release record missing: {path}") from exc
    except json.JSONDecodeError as exc:
        raise DataIntegrityError(f"release record corrupt: {path}") from exc
    if not isinstance(raw, dict):
        raise DataIntegrityError(f"release record corrupt: {path}")
    if "risk_envelope" in raw:
        raise DataIntegrityError("release criteria carries retired key")
    try:
        cutoff = pd.Timestamp(str(raw["design_data_cutoff"])).tz_convert("UTC")
        criteria = _parse_criteria(raw.get("criteria"))
        expected = criteria_digest(criteria)
        stored_digest = str(raw.get("criteria_digest", expected))
        evaluation_digest = raw.get("evaluation_digest")
        verdict = raw.get("verdict")
    except (KeyError, ValueError, TypeError) as exc:
        raise DataIntegrityError(f"release record invalid: {path}: {exc}") from exc
    if stored_digest != expected:
        raise DataIntegrityError(f"release criteria digest mismatch: {path}")
    if verdict is not None and verdict not in ("accept", "reject", "inconclusive", "invalid"):
        raise DataIntegrityError(f"release verdict invalid: {path}")
    sizing = dict(raw.get("sizing", {}))
    raw_amendments = raw.get("implementation_amendments", [])
    if not isinstance(raw_amendments, list):
        raise DataIntegrityError(f"release record invalid: {path}: implementation_amendments must be a list")
    amendments = tuple(_parse_amendment(item) for item in raw_amendments)
    acceptance = _parse_ml_tilt_acceptance(raw.get("ml_tilt_acceptance"))
    return StrategyRelease(
        strategy_id=str(raw.get("strategy_id", canonical)),
        legacy_ids=tuple(raw.get("legacy_ids", ())),
        spec_digest=str(raw.get("spec_digest", "")),
        sizing=sizing,
        design_data_cutoff=cutoff,
        target_capital_usdt=float(raw.get("target_capital_usdt", 0.0)),
        criteria=criteria,
        criteria_digest=stored_digest,
        evaluation_digest=None if evaluation_digest is None else str(evaluation_digest),
        verdict=None if verdict is None else str(verdict),
        implementation_amendments=amendments,
        ml_tilt_acceptance=acceptance,
    )


def record_acceptance(
    strategy_id: str,
    *,
    spec_digest: str,
    evaluation_digest: str,
    root: Path | None = None,
    expected_criteria_digest: str | None = None,
) -> StrategyRelease:
    """Write ``evaluation_digest``/``verdict`` for an ACCEPT whose digests match the file."""
    from src.strategy.targets import resolve_strategy_id  # noqa: PLC0415

    canonical = resolve_strategy_id(strategy_id)
    path = release_path(canonical, root=root)
    release = load_release(canonical, root=root)
    if not spec_digest or release.spec_digest != spec_digest:
        raise DataIntegrityError("accept requires a matching spec digest")
    if not evaluation_digest:
        raise DataIntegrityError("evaluation_digest must be non-empty")
    if expected_criteria_digest is not None and expected_criteria_digest != release.criteria_digest:
        raise DataIntegrityError("accept requires a matching criteria digest")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise DataIntegrityError(f"release record unreadable: {path}") from exc
    raw["evaluation_digest"] = evaluation_digest
    raw["verdict"] = "accept"
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return load_release(canonical, root=root)


def append_implementation_amendment(
    strategy_id: str, amendment: ImplementationAmendment, *, root: Path | None = None,
) -> None:
    """Append one amendment to the release record, leaving every other key byte-equal in parsed form."""
    from src.strategy.targets import resolve_strategy_id  # noqa: PLC0415

    canonical = resolve_strategy_id(strategy_id)
    path = release_path(canonical, root=root)
    release = load_release(canonical, root=root)
    if amendment.from_spec_digest != effective_spec_digest(release):
        raise DataIntegrityError("amendment must start at the effective spec digest")
    _chain_head(release.spec_digest, (*release.implementation_amendments, amendment))
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise DataIntegrityError(f"release record unreadable: {path}") from exc
    raw["implementation_amendments"] = [*raw.get("implementation_amendments", []), asdict(amendment)]
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def ml_tilt_models_cover(accepted: Sequence[tuple[str, str]], running: Sequence[Sequence[str]]) -> bool:
    """True when the running model list extends the accepted one; replaced, removed or reordered models fail."""
    if len(running) < len(accepted):
        return False
    return all(tuple(pair) == tuple(expected) for expected, pair in zip(accepted, running, strict=False))


def record_ml_tilt_acceptance(
    strategy_id: str, acceptance: MlTiltAcceptance, *, root: Path | None = None,
) -> StrategyRelease:
    """Write the ML tilt acceptance block once, into an accepted release record; other keys stay unchanged."""
    from src.strategy.targets import resolve_strategy_id  # noqa: PLC0415

    canonical = resolve_strategy_id(strategy_id)
    path = release_path(canonical, root=root)
    release = load_release(canonical, root=root)
    if release.verdict != "accept":
        raise DataIntegrityError("ml tilt acceptance requires an accept verdict")
    if release.ml_tilt_acceptance is not None:
        raise DataIntegrityError("ml tilt acceptance already recorded")
    block = asdict(acceptance)
    block["models"] = [list(pair) for pair in acceptance.models]
    _parse_ml_tilt_acceptance(block)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise DataIntegrityError(f"release record unreadable: {path}") from exc
    raw["ml_tilt_acceptance"] = block
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return load_release(canonical, root=root)


def ml_tilt_manifest(model_dir: Path, values: MlTiltValues | None = None) -> dict[str, Any]:
    """Run-manifest identity of the ML variant: full digest, model-free definition digest, ordered model shas.

    The definition digest fixes what the book is; the ordered ``[boundary, sha256]`` list lets a resumed run
    accept boundary models appended after it started while still refusing any replaced, removed or reordered model.

    Raises:
        DataIntegrityError: The store has no ``[ml_tilt]`` section, or the model set is empty or invalid.
    """
    from src.strategy.ml_tilt import load_model_set, ml_tilt_signal_digest, values_digest  # noqa: PLC0415
    from src.strategy.targets import FLOW_MOM_TOP20  # noqa: PLC0415

    if values is None:
        values = ml_tilt_values()
    if values is None:
        raise DataIntegrityError("ml tilt requires the [ml_tilt] section in the strategy store")
    models = load_model_set(Path(model_dir), values=values)
    if not models:
        raise DataIntegrityError(f"ml tilt model set is empty: {model_dir}")
    base = strategy_signal_digest(FLOW_MOM_TOP20)
    digest = values_digest(values)
    return {
        "ml_tilt_digest": ml_tilt_signal_digest(base, models, digest),
        "ml_tilt_definition": ml_tilt_signal_digest(base, (), digest),
        "ml_tilt_models": [[model.boundary.isoformat(), model.sha256] for model in models],
    }
