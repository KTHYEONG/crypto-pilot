from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from pathlib import Path

from src.common.errors import DataIntegrityError
from src.market_data.mirror.index import SIDECAR_SUFFIX, read_sidecar

logger = logging.getLogger("MirrorDrill")
_VERBATIM = "verbatim"


@dataclass(frozen=True, slots=True)
class DrillPick:
    sidecar: str
    object_path: str
    key: str
    etag: str
    object_bytes: int
    restored_bytes: int


def _groups(index_dir: Path) -> list[tuple[str, Path]]:
    if not index_dir.is_dir():
        return []
    groups = [(child.name, child) for child in index_dir.iterdir() if child.is_dir() and child.name != _VERBATIM]
    verbatim = index_dir / _VERBATIM
    if verbatim.is_dir():
        groups.extend((f"{_VERBATIM}/{child.name}", child) for child in verbatim.iterdir() if child.is_dir())
    return sorted(groups)


def plan_drill(
    index_dir: Path, *, max_bytes: int, per_group: int, rng: random.Random, max_attempts: int
) -> tuple[DrillPick, ...]:
    """Random committed sources per index group whose download plus restore fits ``max_bytes``; reads sidecars only."""
    if max_bytes <= 0 or per_group < 1 or max_attempts < 1:
        raise ValueError("max_bytes must be > 0, per_group and max_attempts must be >= 1")
    picks: list[DrillPick] = []
    for label, group in _groups(index_dir):
        paths = sorted(group.rglob(f"*{SIDECAR_SUFFIX}"))
        rng.shuffle(paths)
        accepted = 0
        attempts = 0
        for path in paths:
            if accepted == per_group or attempts == max_attempts:
                break
            attempts += 1
            sidecar = read_sidecar(path)
            if not sidecar.sources:
                raise DataIntegrityError(f"sidecar has no sources: {path}")
            record = rng.choice(sidecar.sources)
            if record.storage == "columnar":
                assert record.layout is not None
                restored_bytes = record.layout.csv_bytes
            else:
                restored_bytes = sidecar.object_bytes
            if sidecar.object_bytes + restored_bytes > max_bytes:
                continue
            accepted += 1
            picks.append(
                DrillPick(
                    sidecar=f"{index_dir.name}/{path.relative_to(index_dir).as_posix()}",
                    object_path=sidecar.object_path,
                    key=record.key,
                    etag=record.etag,
                    object_bytes=sidecar.object_bytes,
                    restored_bytes=restored_bytes,
                )
            )
        if accepted == 0:
            logger.warning("[DATA] drill group skipped: %s attempts=%d", label, attempts)
    return tuple(picks)
