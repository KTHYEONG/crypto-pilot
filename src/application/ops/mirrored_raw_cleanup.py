"""Evidence-gated deletion of old crypto-pilot raw files on Drive, limited to what the archive mirror holds.

A file is deleted only when the committed mirror provably holds its content (metrics/bookDepth by checksum,
aggTrades by row comparison). The plan is written as a manifest; apply deletes exactly that manifest's files
after re-checking its hash and every piece of evidence. Deletions go to Drive trash, never a purge.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from src.application.ops.mirrored_raw_proof import TRADE_PATH_PATTERN, TradeProof
from src.common.errors import DataIntegrityError
from src.market_data.mirror.confirm import RemoteEntry, parse_remote_listing
from src.market_data.mirror.index import Sidecar, SourceRecord, iter_index, sidecar_path
from src.market_data.public_archive.store import CoverageRow, iter_coverage_rows

CLEANUP_REMOTE_ROOT: str = "gdrive:quant-lake/live/crypto-pilot/data/public_archive/raw"
CLEANUP_MIRROR_REMOTE_ROOT: str = "gdrive:quant-lake/live/crypto-pilot/archive_mirror"
CLEANUP_DATASETS: tuple[str, ...] = ("metrics", "bookDepth", "aggTrades")

_DAY_CSV_PATH: re.Pattern[str] = re.compile(r"^(metrics|bookDepth)/([^/]+)/(\d{4}-\d{2}-\d{2})\.csv\.zst$")
_RESERVED_SYMBOLS: frozenset[str] = frozenset({"", ".", ".."})
_INDEX_ROOT: Path = Path("index")
_DAY_DATASETS: tuple[str, ...] = ("metrics", "bookDepth")


@dataclass(frozen=True, slots=True)
class DeleteCandidate:
    path: str
    size: int
    md5: str
    mirror_objects: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class CleanupManifest:
    created_at: str
    candidates: tuple[DeleteCandidate, ...]
    kept: tuple[tuple[str, str], ...]


def _is_cleanup_path(path: str) -> bool:
    match = _DAY_CSV_PATH.fullmatch(path)
    if match is not None:
        return match.group(2) not in _RESERVED_SYMBOLS
    trade = TRADE_PATH_PATTERN.fullmatch(path)
    return trade is not None and trade.group(1) not in _RESERVED_SYMBOLS


def _index_listing(entries: Iterable[RemoteEntry], *, allow_identical: bool = False) -> dict[str, RemoteEntry]:
    by_path: dict[str, RemoteEntry] = {}
    for entry in entries:
        if entry.path in by_path:
            # Drive can hold two same-named copies after an upload retry; identical copies are still one proof.
            if allow_identical and by_path[entry.path] == entry and entry.md5 is not None:
                continue
            raise DataIntegrityError(f"duplicate remote path: {entry.path}")
        by_path[entry.path] = entry
    return by_path


def _sidecar_listing_path(object_path: str) -> str:
    return sidecar_path(_INDEX_ROOT, object_path).as_posix()


def _mirror_failure(
    objects: Sequence[tuple[str, str]],
    sidecars_by_object: Mapping[str, Sidecar],
    mirror_by_path: Mapping[str, RemoteEntry],
) -> bool:
    for object_path, object_md5 in objects:
        sidecar = sidecars_by_object.get(object_path)
        if sidecar is None or sidecar.object_md5 != object_md5:
            return True
        entry = mirror_by_path.get(object_path)
        if entry is None or entry.size != sidecar.object_bytes or entry.md5 != sidecar.object_md5:
            return True
        if _sidecar_listing_path(object_path) not in mirror_by_path:
            return True
    return False


def _day_verdict(
    dataset: str,
    symbol: str,
    day: str,
    rows: Sequence[CoverageRow],
    records: Sequence[tuple[Sidecar, SourceRecord]],
) -> tuple[str, tuple[tuple[str, str], ...]]:
    if not rows or rows[-1].status != "ok":
        return "no_coverage", ()
    contents = {row.raw_sha256_content for row in rows if row.raw_sha256_content is not None}
    if len(contents) > 1:
        return "revised", ()
    if not contents:
        return "no_coverage", ()
    content = contents.pop()
    verbatim_expected = rows[-1].raw_sha256
    if not records:
        return "not_mirrored", ()
    matches = [
        (sidecar, record)
        for sidecar, record in records
        if (record.layout is not None and record.layout.csv_sha256 == content)
        or (record.storage == "verbatim" and record.zip_sha256 == verbatim_expected)
    ]
    if not matches:
        return "content_differs", ()
    sidecar, _ = max(matches, key=lambda pair: pair[0].created_at)
    return "", ((sidecar.object_path, sidecar.object_md5),)


def plan_cleanup(
    old_files: Sequence[RemoteEntry],
    coverage: Mapping[str, Sequence[CoverageRow]],
    mirror_sidecars: Iterable[Sidecar],
    mirror_remote: Sequence[RemoteEntry],
    trade_proofs: Sequence[TradeProof],
    *,
    now: datetime,
) -> CleanupManifest:
    """Classify every listed old file as a delete candidate or kept with its first failing reason."""
    if not any(rows for rows in coverage.values()):
        raise DataIntegrityError("empty coverage: refusing to plan")
    sidecars = tuple(mirror_sidecars)
    if not sidecars:
        raise DataIntegrityError("empty mirror index: refusing to plan")
    mirror_by_path = _index_listing(mirror_remote, allow_identical=True)
    if not mirror_by_path:
        raise DataIntegrityError("empty mirror listing: refusing to plan")

    coverage_index: dict[tuple[str, str, date], list[CoverageRow]] = {}
    for dataset, rows in coverage.items():
        for row in rows:
            if row.dataset != dataset:
                raise DataIntegrityError(f"coverage row dataset mismatch in {dataset}")
            coverage_index.setdefault((dataset, row.symbol, row.day), []).append(row)

    sidecars_by_object: dict[str, Sidecar] = {}
    records_index: dict[tuple[str, str, str], list[tuple[Sidecar, SourceRecord]]] = {}
    for sidecar in sidecars:
        if sidecar.object_path in sidecars_by_object:
            raise DataIntegrityError(f"duplicate mirror object: {sidecar.object_path}")
        sidecars_by_object[sidecar.object_path] = sidecar
        if sidecar.dataset not in _DAY_DATASETS:
            continue
        for record in sidecar.sources:
            records_index.setdefault((sidecar.dataset, record.symbol, record.period), []).append((sidecar, record))

    proofs: dict[str, TradeProof] = {proof.path: proof for proof in trade_proofs}
    candidates: list[DeleteCandidate] = []
    kept: list[tuple[str, str]] = []
    for entry in sorted(old_files, key=lambda item: item.path):
        reason, objects = _classify(entry, coverage_index, records_index, proofs, sidecars_by_object, mirror_by_path)
        if reason:
            kept.append((entry.path, reason))
        else:
            candidates.append(DeleteCandidate(path=entry.path, size=entry.size, md5=entry.md5 or "", mirror_objects=objects))
    if len(candidates) + len(kept) != len(old_files):
        raise DataIntegrityError("cleanup plan does not conserve the listed files")  # pragma: no cover - by construction
    return CleanupManifest(
        created_at=now.isoformat(),
        candidates=tuple(candidates),
        kept=tuple(kept),
    )


def _classify(
    entry: RemoteEntry,
    coverage_index: Mapping[tuple[str, str, date], list[CoverageRow]],
    records_index: Mapping[tuple[str, str, str], list[tuple[Sidecar, SourceRecord]]],
    proofs: Mapping[str, TradeProof],
    sidecars_by_object: Mapping[str, Sidecar],
    mirror_by_path: Mapping[str, RemoteEntry],
) -> tuple[str, tuple[tuple[str, str], ...]]:
    if not _is_cleanup_path(entry.path):
        return "bad_path", ()
    if entry.md5 is None:
        return "no_md5", ()
    day_match = _DAY_CSV_PATH.fullmatch(entry.path)
    if day_match is not None:
        dataset, symbol, day = day_match.groups()
        rows = coverage_index.get((dataset, symbol, date.fromisoformat(day)), [])
        records = records_index.get((dataset, symbol, day), [])
        reason, objects = _day_verdict(dataset, symbol, day, rows, records)
        if reason:
            return reason, ()
    else:
        proof = proofs.get(entry.path)
        if proof is None:
            return "not_proven", ()
        if proof.old_size != entry.size or proof.old_md5 != entry.md5:
            return "proof_stale", ()
        if not proof.equal:
            return proof.reason or "content_differs", ()
        objects = proof.mirror_objects
    if _mirror_failure(objects, sidecars_by_object, mirror_by_path):
        return "mirror_unverified", ()
    return "", objects


def write_manifest(path: Path, manifest: CleanupManifest) -> str:
    """Write the manifest as canonical JSON and return the sha256 of the bytes written."""
    payload = {
        "created_at": manifest.created_at,
        "candidates": [
            {
                "path": candidate.path,
                "size": candidate.size,
                "md5": candidate.md5,
                "mirror_objects": [list(item) for item in candidate.mirror_objects],
            }
            for candidate in manifest.candidates
        ],
        "kept": [list(item) for item in manifest.kept],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded)
    return hashlib.sha256(encoded).hexdigest()


def read_manifest(data: bytes) -> CleanupManifest:
    """Parse manifest bytes; any missing or mistyped field fails closed."""
    try:
        payload = json.loads(data)
        candidates = tuple(
            DeleteCandidate(
                path=str(item["path"]),
                size=int(item["size"]),
                md5=str(item["md5"]),
                mirror_objects=tuple((str(p), str(m)) for p, m in item["mirror_objects"]),
            )
            for item in payload["candidates"]
        )
        kept = tuple((str(p), str(r)) for p, r in payload["kept"])
        return CleanupManifest(created_at=str(payload["created_at"]), candidates=candidates, kept=kept)
    except (KeyError, TypeError, ValueError) as exc:
        raise DataIntegrityError(f"malformed cleanup manifest: {exc}") from exc


def read_coverage_dir(root: Path) -> dict[str, tuple[CoverageRow, ...]]:
    """Every coverage row of each cleanup dataset, in file order, from ``<root>/_coverage/<dataset>.jsonl``."""
    return {dataset: iter_coverage_rows(root, dataset) for dataset in CLEANUP_DATASETS}


def read_mirror_sidecars(mirror_index: Path) -> tuple[Sidecar, ...]:
    """Committed sidecars of the cleanup datasets under a local copy of the mirror ``index`` directory."""
    return tuple(sidecar for dataset in CLEANUP_DATASETS for sidecar in iter_index(mirror_index, dataset))


def list_remote_root(
    rclone: str, root: str, *, runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run
) -> tuple[RemoteEntry, ...]:
    """Recursive file listing with hashes; any rclone failure aborts."""
    completed = runner(
        [rclone, "lsjson", "-R", "--hash", "--files-only", root], capture_output=True, text=True, check=False
    )
    if completed.returncode != 0:
        raise RuntimeError(f"rclone lsjson failed for {root}: rc={completed.returncode} err={completed.stderr.strip()}")
    return parse_remote_listing(completed.stdout)


def apply_manifest(
    manifest_path: Path,
    *,
    expected_sha256: str,
    rclone: str,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, int]:
    """Delete the manifest's candidates from the fixed old root after re-verifying every piece of evidence."""
    data = manifest_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256.strip().lower():
        raise DataIntegrityError("manifest sha256 differs from the approved value; refusing to apply")
    manifest = read_manifest(data)
    for candidate in manifest.candidates:
        if not _is_cleanup_path(candidate.path):
            raise DataIntegrityError(f"candidate path outside the cleanup scope: {candidate.path}")

    old_now = _index_listing(list_remote_root(rclone, CLEANUP_REMOTE_ROOT, runner=runner))
    mirror_now = _index_listing(
        list_remote_root(rclone, CLEANUP_MIRROR_REMOTE_ROOT, runner=runner), allow_identical=True
    )
    for candidate in manifest.candidates:
        for object_path, object_md5 in candidate.mirror_objects:
            mirror_entry = mirror_now.get(object_path)
            if mirror_entry is None or mirror_entry.md5 != object_md5:
                raise DataIntegrityError(f"mirror evidence changed before apply: {object_path}")
        current = old_now.get(candidate.path)
        if current is not None and (current.size != candidate.size or current.md5 != candidate.md5):
            raise DataIntegrityError(f"candidate changed before apply: {candidate.path}")

    present = [candidate.path for candidate in manifest.candidates if candidate.path in old_now]
    absent = len(manifest.candidates) - len(present)
    if present:
        files_from = manifest_path.with_name(manifest_path.name + ".delete-list")
        files_from.write_text("\n".join(present) + "\n", encoding="utf-8")
        try:
            completed = runner(
                [
                    rclone,
                    "delete",
                    CLEANUP_REMOTE_ROOT,
                    "--files-from",
                    str(files_from),
                    "--drive-use-trash=true",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        finally:
            files_from.unlink(missing_ok=True)
        if completed.returncode != 0:
            raise RuntimeError(f"rclone delete failed rc={completed.returncode}: {completed.stderr.strip()}")

    after = _index_listing(list_remote_root(rclone, CLEANUP_REMOTE_ROOT, runner=runner))
    for candidate in manifest.candidates:
        if candidate.path in after:
            raise DataIntegrityError(f"candidate still present after delete: {candidate.path}")
    candidate_paths = {candidate.path for candidate in manifest.candidates}
    for path in old_now:
        if path not in candidate_paths and path not in after:
            raise DataIntegrityError(f"non-candidate file disappeared during cleanup: {path}")
    return {"deleted": len(present), "already_deleted": absent, "kept": len(manifest.kept)}


def summarize_plan(manifest: CleanupManifest, sizes: Mapping[str, int]) -> dict[str, Counter[str]]:
    """Counts of candidates and kept reasons per dataset; bytes per dataset are read from ``sizes`` by path."""
    result: dict[str, Counter[str]] = {}
    for candidate in manifest.candidates:
        dataset = candidate.path.split("/", 1)[0]
        result.setdefault(dataset, Counter())["candidate"] += 1
        result[dataset]["candidate_bytes"] += candidate.size
    for path, reason in manifest.kept:
        dataset = path.split("/", 1)[0]
        result.setdefault(dataset, Counter())[f"kept:{reason}"] += 1
        result[dataset][f"kept_bytes:{reason}"] += sizes.get(path, 0)
    return result
