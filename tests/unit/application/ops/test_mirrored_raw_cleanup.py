from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from src.application.ops import mirrored_raw_cleanup as cleanup
from src.application.ops.mirrored_raw_proof import TradeProof
from src.common.errors import DataIntegrityError
from src.market_data.mirror.codec import SourceLayout
from src.market_data.mirror.confirm import RemoteEntry
from src.market_data.mirror.index import Sidecar, SourceRecord, sidecar_path
from src.market_data.public_archive.store import CoverageRow

NOW = datetime(2026, 12, 19, tzinfo=UTC)
OLD = cleanup.CLEANUP_REMOTE_ROOT
MIRROR = cleanup.CLEANUP_MIRROR_REMOTE_ROOT
DAY = date(2026, 1, 1)
CONTENT = "c" * 64


def _md5(data: bytes) -> str:
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def _coverage(
    dataset: str, symbol: str, contents: list[str | None], *, day: date = DAY, status: str = "ok", raw: str = "r" * 64
) -> CoverageRow:
    return CoverageRow(
        dataset=dataset,
        symbol=symbol,
        day=day,
        status=status,  # type: ignore[arg-type]
        raw_sha256=raw,
        rows=10,
        recorded_at=pd.Timestamp("2026-12-01", tz="UTC"),
        detail=None,
        raw_sha256_content=contents[-1] if contents else None,
        raw_tier=True,
    )


def _day_sidecar(dataset: str, symbol: str, *, csv_sha: str = CONTENT, period: str = "2026-01-01") -> Sidecar:
    object_path = f"objects/{dataset}/2026-01/{symbol}-{period}.parquet"
    record = SourceRecord(
        key=f"data/futures/um/daily/{dataset}/{symbol}/{symbol}-{dataset}-{period}.zip",
        etag="etag-1",
        zip_sha256="z" * 64,
        symbol=symbol,
        period=period,
        source_index=0,
        storage="columnar",
        layout=SourceLayout(header_line=None, trailing_newline=True, csv_sha256=csv_sha, csv_bytes=10),
    )
    return Sidecar(
        format_version=1,
        dataset=dataset,
        month="2026-01",
        object_path=object_path,
        object_bytes=100,
        object_md5="a" * 32,
        object_sha256="b" * 64,
        created_at="2026-12-02T00:00:00+00:00",
        sources=(record,),
    )


def _trade_sidecar() -> Sidecar:
    return Sidecar(
        format_version=1,
        dataset="aggTrades",
        month="2026-01",
        object_path="objects/aggTrades/2026-01/x.parquet",
        object_bytes=10,
        object_md5="f" * 32,
        object_sha256="b" * 64,
        created_at="2026-12-02T00:00:00+00:00",
        sources=(),
    )


def _mirror_listing(sidecars: list[Sidecar]) -> list[RemoteEntry]:
    entries: list[RemoteEntry] = []
    for sidecar in sidecars:
        entries.append(RemoteEntry(sidecar.object_path, sidecar.object_bytes, sidecar.object_md5))
        entries.append(RemoteEntry(sidecar_path(Path("index"), sidecar.object_path).as_posix(), 50, "d" * 32))
    return entries


def _proof(path: str, *, equal: bool = True, reason: str | None = None, old_size: int = 1000, old_md5: str = "e" * 32,
           mirror: tuple[tuple[str, str], ...] = (("objects/aggTrades/2026-01/x.parquet", "f" * 32),)) -> TradeProof:
    return TradeProof(path=path, old_size=old_size, old_md5=old_md5, equal=equal, reason=reason, rows=5, mirror_objects=mirror)


def _world() -> dict[str, object]:
    """One plausible inventory: a proven metrics day, a proven bookDepth day, and a proven aggTrades month."""
    sidecars = [
        _day_sidecar("metrics", "BTCUSDT"),
        _day_sidecar("bookDepth", "BTCUSDT"),
        _trade_sidecar(),
    ]
    coverage = {
        "metrics": (_coverage("metrics", "BTCUSDT", [CONTENT]),),
        "bookDepth": (_coverage("bookDepth", "BTCUSDT", [CONTENT]),),
        "aggTrades": (),
    }
    old = [
        RemoteEntry("metrics/BTCUSDT/2026-01-01.csv.zst", 100, "1" * 32),
        RemoteEntry("bookDepth/BTCUSDT/2026-01-01.csv.zst", 200, "2" * 32),
        RemoteEntry("aggTrades/BTCUSDT/202601.parquet", 1000, "e" * 32),
    ]
    proofs = [_proof("aggTrades/BTCUSDT/202601.parquet", mirror=(("objects/aggTrades/2026-01/x.parquet", "f" * 32),))]
    mirror_remote = _mirror_listing(sidecars)
    return {"sidecars": sidecars, "coverage": coverage, "old": old, "proofs": proofs, "mirror_remote": mirror_remote}


def _plan(world: dict[str, object], **overrides: object) -> cleanup.CleanupManifest:
    args = {**world, **overrides}
    return cleanup.plan_cleanup(
        args["old"],  # type: ignore[arg-type]
        args["coverage"],  # type: ignore[arg-type]
        args["sidecars"],  # type: ignore[arg-type]
        args["mirror_remote"],  # type: ignore[arg-type]
        args["proofs"],  # type: ignore[arg-type]
        now=NOW,
    )


def test_only_proven_files_are_candidates() -> None:
    world = _world()
    old = list(world["old"])  # type: ignore[arg-type]
    d2, d3, d4, d5, d6 = (date(2026, 1, day) for day in (2, 3, 4, 5, 6))
    old += [
        RemoteEntry("klines/BTCUSDT/2026-01-01.csv.zst", 1, "3" * 32),
        RemoteEntry("metrics/BTCUSDT/2026-01-01.csv.zst.tmp", 1, "3" * 32),
        RemoteEntry("metrics/ETHUSDT/2026-01-01.csv.zst", 1, None),
        RemoteEntry("metrics/ETHUSDT/2026-01-02.csv.zst", 1, "4" * 32),
        RemoteEntry("metrics/ETHUSDT/2026-01-03.csv.zst", 1, "5" * 32),
        RemoteEntry("metrics/ETHUSDT/2026-01-04.csv.zst", 1, "6" * 32),
        RemoteEntry("metrics/ETHUSDT/2026-01-05.csv.zst", 1, "6" * 32),
        RemoteEntry("metrics/ETHUSDT/2026-01-06.csv.zst", 1, "6" * 32),
        RemoteEntry("metrics/SOLUSDT/2026-01-01.csv.zst", 1, "6" * 32),
        RemoteEntry("aggTrades/ETHUSDT/202601.parquet", 1, "7" * 32),
        RemoteEntry("aggTrades/SOLUSDT/202601.parquet", 1, "8" * 32),
        RemoteEntry("aggTrades/XRPUSDT/202601.parquet", 1, "9" * 32),
        RemoteEntry("aggTrades/DOGEUSDT/202601.parquet", 1, "a" * 32),
    ]
    coverage = dict(world["coverage"])  # type: ignore[arg-type]
    coverage["metrics"] = (
        *coverage["metrics"],
        _coverage("metrics", "ETHUSDT", ["x" * 64], day=d2),
        _coverage("metrics", "ETHUSDT", ["y" * 64], day=d2),
        _coverage("metrics", "ETHUSDT", [CONTENT], day=d3),
        _coverage("metrics", "ETHUSDT", ["p" * 64], day=d4),
        _coverage("metrics", "ETHUSDT", [CONTENT], day=d5),
        _coverage("metrics", "SOLUSDT", [CONTENT]),
    )
    sidecars = list(world["sidecars"])  # type: ignore[arg-type]
    sidecars += [
        _day_sidecar("metrics", "ETHUSDT", csv_sha="q" * 64, period="2026-01-04"),
        _day_sidecar("metrics", "ETHUSDT", csv_sha=CONTENT, period="2026-01-05"),
    ]
    mirror_remote = _mirror_listing([s for s in sidecars if "2026-01-05" not in s.object_path])
    proofs = list(world["proofs"])  # type: ignore[arg-type]
    proofs += [
        _proof("aggTrades/ETHUSDT/202601.parquet", equal=False, reason="content_differs", old_size=1, old_md5="7" * 32),
        _proof("aggTrades/SOLUSDT/202601.parquet", old_size=1, old_md5="0" * 32),
        _proof("aggTrades/DOGEUSDT/202601.parquet", equal=False, reason="not_mirrored", old_size=1, old_md5="a" * 32),
    ]

    manifest = cleanup.plan_cleanup(old, coverage, sidecars, mirror_remote, proofs, now=NOW)  # type: ignore[arg-type]

    assert dict(manifest.kept) == {
        "aggTrades/DOGEUSDT/202601.parquet": "not_mirrored",
        "aggTrades/ETHUSDT/202601.parquet": "content_differs",
        "aggTrades/SOLUSDT/202601.parquet": "proof_stale",
        "aggTrades/XRPUSDT/202601.parquet": "not_proven",
        "klines/BTCUSDT/2026-01-01.csv.zst": "bad_path",
        "metrics/BTCUSDT/2026-01-01.csv.zst.tmp": "bad_path",
        "metrics/ETHUSDT/2026-01-01.csv.zst": "no_md5",
        "metrics/ETHUSDT/2026-01-02.csv.zst": "revised",
        "metrics/ETHUSDT/2026-01-03.csv.zst": "not_mirrored",
        "metrics/ETHUSDT/2026-01-04.csv.zst": "content_differs",
        "metrics/ETHUSDT/2026-01-05.csv.zst": "mirror_unverified",
        "metrics/ETHUSDT/2026-01-06.csv.zst": "no_coverage",
        "metrics/SOLUSDT/2026-01-01.csv.zst": "not_mirrored",
    }
    assert sorted(c.path for c in manifest.candidates) == [
        "aggTrades/BTCUSDT/202601.parquet",
        "bookDepth/BTCUSDT/2026-01-01.csv.zst",
        "metrics/BTCUSDT/2026-01-01.csv.zst",
    ]
    assert len(manifest.candidates) + len(manifest.kept) == len(old)


def test_revised_day_is_kept() -> None:
    world = _world()
    coverage = dict(world["coverage"])  # type: ignore[arg-type]
    coverage["metrics"] = (_coverage("metrics", "BTCUSDT", ["a" * 64]), _coverage("metrics", "BTCUSDT", ["b" * 64]))
    manifest = _plan(world, coverage=coverage)
    assert dict(manifest.kept)["metrics/BTCUSDT/2026-01-01.csv.zst"] == "revised"


def test_stale_trade_proof_is_kept() -> None:
    world = _world()
    proofs = [_proof("aggTrades/BTCUSDT/202601.parquet", old_size=999)]
    manifest = _plan(world, proofs=proofs)
    assert dict(manifest.kept)["aggTrades/BTCUSDT/202601.parquet"] == "proof_stale"


@pytest.mark.parametrize("key", ["coverage", "sidecars", "mirror_remote"])
def test_empty_evidence_raises(key: str) -> None:
    world = _world()
    overrides: dict[str, object] = (
        {"coverage": {"metrics": (), "bookDepth": (), "aggTrades": ()}} if key == "coverage" else {key: []}
    )
    with pytest.raises(DataIntegrityError):
        _plan(world, **overrides)


def test_write_and_read_manifest_round_trip(tmp_path: Path) -> None:
    manifest = _plan(_world())
    target = tmp_path / "manifest.json"
    digest = cleanup.write_manifest(target, manifest)
    assert digest == hashlib.sha256(target.read_bytes()).hexdigest()
    assert cleanup.read_manifest(target.read_bytes()) == manifest


class FakeRemote:
    """In-memory rclone stand-in: lsjson and delete only; any other verb fails the test."""

    def __init__(self, files: dict[str, bytes], on_delete: Callable[[dict[str, bytes]], None] | None = None) -> None:
        self.files = dict(files)
        self.calls: list[list[str]] = []
        self.on_delete = on_delete

    def __call__(self, argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(argv))
        if argv[1] == "lsjson":
            root = argv[-1]
            entries = [
                {"Path": key[len(root) + 1 :], "Size": len(value), "Hashes": {"md5": _md5(value)}, "IsDir": False}
                for key, value in self.files.items()
                if key.startswith(root + "/")
            ]
            return subprocess.CompletedProcess(argv, 0, json.dumps(entries), "")
        if argv[1] == "delete":
            root = argv[2]
            listed = Path(argv[argv.index("--files-from") + 1]).read_text(encoding="utf-8").split()
            for rel in listed:
                self.files.pop(f"{root}/{rel}", None)
            if self.on_delete is not None:
                self.on_delete(self.files)
            return subprocess.CompletedProcess(argv, 0, "", "")
        raise AssertionError(f"unexpected rclone verb {argv[1]}")


def _apply_world(tmp_path: Path) -> tuple[Path, str, dict[str, bytes]]:
    candidate_bytes = b"old-candidate"
    kept_bytes = b"old-kept"
    mirror_object = b"mirror-object"
    files = {
        f"{OLD}/metrics/BTCUSDT/2026-01-01.csv.zst": candidate_bytes,
        f"{OLD}/metrics/BTCUSDT/2026-01-02.csv.zst": kept_bytes,
        f"{MIRROR}/objects/metrics/2026-01/BTCUSDT-2026-01-01.parquet": mirror_object,
        f"{MIRROR}/index/metrics/2026-01/BTCUSDT-2026-01-01.json.zst": b"sidecar",
    }
    manifest = cleanup.CleanupManifest(
        created_at=NOW.isoformat(),
        candidates=(
            cleanup.DeleteCandidate(
                path="metrics/BTCUSDT/2026-01-01.csv.zst",
                size=len(candidate_bytes),
                md5=_md5(candidate_bytes),
                mirror_objects=(("objects/metrics/2026-01/BTCUSDT-2026-01-01.parquet", _md5(mirror_object)),),
            ),
        ),
        kept=(("metrics/BTCUSDT/2026-01-02.csv.zst", "revised"),),
    )
    path = tmp_path / "manifest.json"
    digest = cleanup.write_manifest(path, manifest)
    return path, digest, files


def test_apply_refuses_changed_manifest(tmp_path: Path) -> None:
    path, _digest, files = _apply_world(tmp_path)
    fake = FakeRemote(files)
    with pytest.raises(DataIntegrityError):
        cleanup.apply_manifest(path, expected_sha256="0" * 64, rclone="rclone", runner=fake)
    assert fake.calls == []


@pytest.mark.parametrize("bad", ["../metrics/BTCUSDT/2026-01-01.csv.zst", "/metrics/BTCUSDT/2026-01-01.csv.zst",
                                 "metrics/../2026-01-01.csv.zst", "aggTrades_slice/BTCUSDT/202601.parquet",
                                 "metrics/BTCUSDT/2026-01-01.csv.zst.tmp"])
def test_apply_rejects_escaping_or_foreign_paths(tmp_path: Path, bad: str) -> None:
    manifest = cleanup.CleanupManifest(
        created_at=NOW.isoformat(),
        candidates=(cleanup.DeleteCandidate(path=bad, size=1, md5="a" * 32, mirror_objects=()),),
        kept=(),
    )
    path = tmp_path / "manifest.json"
    digest = cleanup.write_manifest(path, manifest)
    fake = FakeRemote({f"{OLD}/{bad}": b"x"})
    with pytest.raises(DataIntegrityError):
        cleanup.apply_manifest(path, expected_sha256=digest, rclone="rclone", runner=fake)
    assert fake.calls == []


def test_apply_aborts_when_evidence_changed(tmp_path: Path) -> None:
    path, digest, files = _apply_world(tmp_path)
    files[f"{MIRROR}/objects/metrics/2026-01/BTCUSDT-2026-01-01.parquet"] = b"changed"
    fake = FakeRemote(files)
    with pytest.raises(DataIntegrityError):
        cleanup.apply_manifest(path, expected_sha256=digest, rclone="rclone", runner=fake)
    assert not any(call[1] == "delete" for call in fake.calls)


def test_apply_deletes_exactly_the_manifest_under_the_fixed_root(tmp_path: Path) -> None:
    path, digest, files = _apply_world(tmp_path)
    fake = FakeRemote(files)
    result = cleanup.apply_manifest(path, expected_sha256=digest, rclone="rclone", runner=fake)

    assert result == {"deleted": 1, "already_deleted": 0, "kept": 1}
    deletes = [call for call in fake.calls if call[1] == "delete"]
    assert len(deletes) == 1
    assert deletes[0][2] == OLD
    assert "--drive-use-trash=true" in deletes[0]
    assert "--drive-use-trash=false" not in deletes[0]
    assert {call[1] for call in fake.calls} == {"lsjson", "delete"}
    assert f"{OLD}/metrics/BTCUSDT/2026-01-01.csv.zst" not in fake.files
    assert f"{OLD}/metrics/BTCUSDT/2026-01-02.csv.zst" in fake.files
    assert not path.with_name(path.name + ".delete-list").exists()


def test_apply_detects_collateral_disappearance(tmp_path: Path) -> None:
    path, digest, files = _apply_world(tmp_path)

    def drop_kept(remaining: dict[str, bytes]) -> None:
        remaining.pop(f"{OLD}/metrics/BTCUSDT/2026-01-02.csv.zst", None)

    with pytest.raises(DataIntegrityError):
        cleanup.apply_manifest(path, expected_sha256=digest, rclone="rclone", runner=FakeRemote(files, drop_kept))


def test_apply_rerun_counts_already_deleted(tmp_path: Path) -> None:
    path, digest, files = _apply_world(tmp_path)
    fake = FakeRemote(files)
    cleanup.apply_manifest(path, expected_sha256=digest, rclone="rclone", runner=fake)
    again = cleanup.apply_manifest(path, expected_sha256=digest, rclone="rclone", runner=fake)
    assert again == {"deleted": 0, "already_deleted": 1, "kept": 1}


def test_apply_detects_disappearance_of_unlisted_file_present_at_apply(tmp_path: Path) -> None:
    path, digest, files = _apply_world(tmp_path)
    appeared = f"{OLD}/metrics/BTCUSDT/2026-01-03.csv.zst"
    files[appeared] = b"appeared-after-plan"

    def drop_appeared(remaining: dict[str, bytes]) -> None:
        remaining.pop(appeared, None)

    with pytest.raises(DataIntegrityError, match="non-candidate file disappeared"):
        cleanup.apply_manifest(path, expected_sha256=digest, rclone="rclone", runner=FakeRemote(files, drop_appeared))
