from __future__ import annotations

import io
import subprocess
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from src.application.ops import mirrored_raw_cleanup as cleanup
from src.application.ops import mirrored_raw_proof as proof
from src.common.errors import DataIntegrityError
from src.market_data.mirror.confirm import RemoteEntry
from src.market_data.mirror.index import Sidecar, SourceRecord
from src.market_data.mirror.packing import file_digests
from src.market_data.public_archive.store import CoverageRow
from tests.unit.application.ops.test_mirrored_raw_cleanup import (
    NOW,
    OLD,
    FakeRemote,
    _apply_world,
)
from tests.unit.application.ops.test_mirrored_raw_edges import _build_columnar, _csv, _old

START_MS = 1_704_067_200_000


def _verbatim_zip(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for name, body in members.items():
            zf.writestr(name, body)
    return buffer.getvalue()


def _verbatim_sidecar(root: Path, zip_bytes: bytes, *, name: str = "verbatim.parquet") -> Sidecar:
    import hashlib

    from src.market_data.mirror.index import sidecar_path, write_sidecar

    object_path = f"objects/aggTrades/2024-01/{name}"
    target = root / object_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(zip_bytes)
    digest = hashlib.sha256(zip_bytes).hexdigest()
    sidecar = Sidecar(
        format_version=1,
        dataset="aggTrades",
        month="2024-01",
        object_path=object_path,
        object_bytes=len(zip_bytes),
        object_md5=file_digests(target)[0],
        object_sha256=digest,
        created_at="2024-02-01T00:00:00+00:00",
        sources=(
            SourceRecord(
                key="k-verbatim",
                etag="e-verbatim",
                zip_sha256=digest,
                symbol="BTCUSDT",
                period="2024-01-01",
                source_index=0,
                storage="verbatim",
                layout=None,
            ),
        ),
    )
    write_sidecar(sidecar_path(root / "index", object_path), sidecar)
    return sidecar


def test_trade_proof_ignores_sidecars_of_other_datasets(tmp_path: Path) -> None:
    root = tmp_path / "mirror"
    trade = _build_columnar(root, "2024-01-01", [START_MS, START_MS + 3_600_000], "k1", "2024-02-01T00:00:00+00:00")
    from dataclasses import replace

    metrics_like = replace(trade, dataset="metrics")
    old = _old(tmp_path, _csv([START_MS, START_MS + 3_600_000]))

    result = proof.prove_trade_file(
        old, "aggTrades/BTCUSDT/202401.parquet", [metrics_like, trade], lambda sc: root / sc.object_path, tmp_path / "w"
    )

    assert result.equal is True


def test_verbatim_zip_with_two_csv_members_raises(tmp_path: Path) -> None:
    root = tmp_path / "mirror"
    sidecar = _verbatim_sidecar(root, _verbatim_zip({"a.csv": _csv([START_MS]).decode(), "b.csv": "x\n"}))
    old = _old(tmp_path, _csv([START_MS]))
    with pytest.raises(DataIntegrityError, match="expected one csv member"):
        proof.prove_trade_file(old, "aggTrades/BTCUSDT/202401.parquet", [sidecar], lambda sc: root / sc.object_path, tmp_path / "w")


def test_null_transact_time_in_mirror_source_raises(tmp_path: Path) -> None:
    root = tmp_path / "mirror"
    body = f"{_csv([START_MS]).decode().splitlines()[0]}\n1,100.5,2.25,1,1,,false\n"
    sidecar = _verbatim_sidecar(root, _verbatim_zip({"a.csv": body}))
    old = _old(tmp_path, _csv([START_MS]))
    with pytest.raises(DataIntegrityError):
        proof.prove_trade_file(old, "aggTrades/BTCUSDT/202401.parquet", [sidecar], lambda sc: root / sc.object_path, tmp_path / "w")


class _Runner:
    """Serves copyto from a map; can fail the call or corrupt the bytes of mirror objects."""

    def __init__(self, files: dict[str, Path], *, fail: bool = False, corrupt_objects: bool = False) -> None:
        self.files = files
        self.fail = fail
        self.corrupt_objects = corrupt_objects

    def __call__(self, argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        if self.fail:
            return subprocess.CompletedProcess(argv, 1, "", "network down")
        target = Path(argv[3])
        target.parent.mkdir(parents=True, exist_ok=True)
        if self.corrupt_objects and "/objects/" in argv[2]:
            target.write_bytes(b"corrupted")
        else:
            target.write_bytes(self.files[argv[2]].read_bytes())
        return subprocess.CompletedProcess(argv, 0, "", "")


def _single_month(tmp_path: Path) -> tuple[Path, RemoteEntry, dict[str, Path]]:
    root = tmp_path / "mirror"
    sidecar = _build_columnar(root, "2024-01-01", [START_MS], "k1", "2024-02-01T00:00:00+00:00")
    old = _old(tmp_path, _csv([START_MS]))
    entry = RemoteEntry("aggTrades/BTCUSDT/202401.parquet", old.stat().st_size, file_digests(old)[0])
    files = {"fake:old/aggTrades/BTCUSDT/202401.parquet": old, f"fake:mirror/{sidecar.object_path}": root / sidecar.object_path}
    return root / "index", entry, files


def _kwargs(tmp_path: Path, runner: object) -> dict[str, object]:
    return {
        "work_dir": tmp_path / "work",
        "ledger": tmp_path / "ledger.jsonl",
        "remote_root": "fake:old",
        "mirror_remote_root": "fake:mirror",
        "rclone": "rclone",
        "runner": runner,
    }


def test_rclone_copy_failure_aborts(tmp_path: Path) -> None:
    index, entry, files = _single_month(tmp_path)
    with pytest.raises(RuntimeError, match="rclone copyto failed"):
        proof.run_trade_proofs((entry,), index, **_kwargs(tmp_path, _Runner(files, fail=True)))


def test_mirror_object_mismatch_with_sidecar_raises(tmp_path: Path) -> None:
    index, entry, files = _single_month(tmp_path)
    with pytest.raises(DataIntegrityError, match="mirror object differs"):
        proof.run_trade_proofs((entry,), index, **_kwargs(tmp_path, _Runner(files, corrupt_objects=True)))


def test_listed_file_without_md5_raises(tmp_path: Path) -> None:
    index, entry, files = _single_month(tmp_path)
    no_md5 = RemoteEntry(entry.path, entry.size, None)
    with pytest.raises(DataIntegrityError, match="without md5"):
        proof.run_trade_proofs((no_md5,), index, **_kwargs(tmp_path, _Runner(files)))


def test_leftover_scratch_from_interrupted_run_is_replaced(tmp_path: Path) -> None:
    index, entry, files = _single_month(tmp_path)
    leftover = tmp_path / "work" / "file_1"
    leftover.mkdir(parents=True)
    (leftover / "junk").write_text("x", encoding="utf-8")

    proofs = proof.run_trade_proofs((entry,), index, **_kwargs(tmp_path, _Runner(files)))

    assert proofs[0].equal is True
    assert not leftover.exists()


def test_plan_sidecar_file_missing_from_listing_is_mirror_unverified() -> None:
    from src.market_data.mirror.codec import SourceLayout

    object_path = "objects/metrics/2026-01/BTCUSDT-2026-01-01.parquet"
    sidecar = Sidecar(
        format_version=1,
        dataset="metrics",
        month="2026-01",
        object_path=object_path,
        object_bytes=100,
        object_md5="a" * 32,
        object_sha256="b" * 64,
        created_at="2026-12-02T00:00:00+00:00",
        sources=(
            SourceRecord(
                key="k",
                etag="e",
                zip_sha256="z" * 64,
                symbol="BTCUSDT",
                period="2026-01-01",
                source_index=0,
                storage="columnar",
                layout=SourceLayout(header_line=None, trailing_newline=True, csv_sha256="c" * 64, csv_bytes=10),
            ),
        ),
    )
    coverage = {
        "metrics": (
            CoverageRow(
                dataset="metrics",
                symbol="BTCUSDT",
                day=date(2026, 1, 1),
                status="ok",
                raw_sha256="r" * 64,
                rows=1,
                recorded_at=pd.Timestamp("2026-12-01", tz="UTC"),
                detail=None,
                raw_sha256_content="c" * 64,
                raw_tier=True,
            ),
        ),
        "bookDepth": (),
        "aggTrades": (),
    }
    entry = RemoteEntry("metrics/BTCUSDT/2026-01-01.csv.zst", 100, "1" * 32)
    listing = [RemoteEntry(object_path, 100, "a" * 32)]
    manifest = cleanup.plan_cleanup([entry], coverage, [sidecar], listing, [], now=NOW)
    assert dict(manifest.kept) == {entry.path: "mirror_unverified"}


def test_candidate_changed_before_apply_aborts(tmp_path: Path) -> None:
    path, digest, files = _apply_world(tmp_path)
    files[f"{OLD}/metrics/BTCUSDT/2026-01-01.csv.zst"] = b"changed-size-content"
    fake = FakeRemote(files)
    with pytest.raises(DataIntegrityError, match="candidate changed"):
        cleanup.apply_manifest(path, expected_sha256=digest, rclone="rclone", runner=fake)
    assert not any(call[1] == "delete" for call in fake.calls)


def test_delete_failure_raises(tmp_path: Path) -> None:
    path, digest, files = _apply_world(tmp_path)
    fake = FakeRemote(files)

    def failing(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if argv[1] == "delete":
            return subprocess.CompletedProcess(argv, 5, "", "quota")
        return fake(argv, **kwargs)

    with pytest.raises(RuntimeError, match="rclone delete failed"):
        cleanup.apply_manifest(path, expected_sha256=digest, rclone="rclone", runner=failing)


def test_candidate_still_present_after_delete_raises(tmp_path: Path) -> None:
    path, digest, files = _apply_world(tmp_path)
    fake = FakeRemote(files)

    def ignores_delete(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if argv[1] == "delete":
            return subprocess.CompletedProcess(argv, 0, "", "")
        return fake(argv, **kwargs)

    with pytest.raises(DataIntegrityError, match="still present"):
        cleanup.apply_manifest(path, expected_sha256=digest, rclone="rclone", runner=ignores_delete)


def test_summarize_plan_counts_candidates_and_kept_bytes() -> None:
    manifest = cleanup.CleanupManifest(
        created_at=NOW.isoformat(),
        candidates=(cleanup.DeleteCandidate("metrics/BTCUSDT/2026-01-01.csv.zst", 7, "a" * 32, ()),),
        kept=(("metrics/BTCUSDT/2026-01-02.csv.zst", "revised"),),
    )
    summary = cleanup.summarize_plan(manifest, {"metrics/BTCUSDT/2026-01-02.csv.zst": 11})
    assert summary["metrics"]["candidate"] == 1
    assert summary["metrics"]["candidate_bytes"] == 7
    assert summary["metrics"]["kept:revised"] == 1
    assert summary["metrics"]["kept_bytes:revised"] == 11


def test_read_coverage_dir_and_sidecars_on_absent_root(tmp_path: Path) -> None:
    coverage = cleanup.read_coverage_dir(tmp_path)
    assert set(coverage) == {"metrics", "bookDepth", "aggTrades"}
    assert all(rows == () for rows in coverage.values())
    assert cleanup.read_mirror_sidecars(tmp_path / "index") == ()


def test_read_coverage_dir_parses_ledger_lines(tmp_path: Path) -> None:
    ledger = tmp_path / "_coverage"
    ledger.mkdir()
    line = (
        '{"dataset": "metrics", "day": "2026-01-01", "detail": null, "raw_sha256": "r", '
        '"recorded_at": "2026-12-01T00:00:00+00:00", "raw_sha256_content": "c", "raw_tier": true, '
        '"rows": 1, "status": "ok", "symbol": "BTCUSDT"}'
    )
    (ledger / "metrics.jsonl").write_text(line + "\n\n", encoding="utf-8")
    coverage = cleanup.read_coverage_dir(tmp_path)
    assert len(coverage["metrics"]) == 1
    assert coverage["metrics"][0].symbol == "BTCUSDT"
