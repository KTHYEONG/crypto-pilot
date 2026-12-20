from __future__ import annotations

import hashlib
import io
import subprocess
import zipfile
from datetime import UTC, date, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd
import pytest

from src.application.ops import mirrored_raw_cleanup as cleanup
from src.application.ops import mirrored_raw_proof as proof
from src.common.errors import DataIntegrityError
from src.market_data.mirror.codec import SourceLayout
from src.market_data.mirror.confirm import RemoteEntry
from src.market_data.mirror.index import Sidecar, SourceRecord, sidecar_path, write_sidecar
from src.market_data.mirror.packing import file_digests
from src.market_data.public_archive.fetch import iter_agg_trade_csv_batches
from src.market_data.public_archive.store import CoverageRow, write_raw_agg_trades

NOW = datetime(2026, 12, 19, tzinfo=UTC)
START_MS = 1_704_067_200_000
HEADER = "agg_trade_id,price,quantity,first_trade_id,last_trade_id,transact_time,is_buyer_maker"
CONTENT = "c" * 64


def _csv(times: list[int]) -> bytes:
    rows = "".join(
        f"{(t - START_MS) // 3_600_000 + 1},100.5,2.25,1,1,{t},false\n" for t in times
    )
    return f"{HEADER}\n{rows}".encode("ascii")


def _old(tmp_path: Path, csv: bytes) -> Path:
    csv_path = tmp_path / "old.csv"
    csv_path.write_bytes(csv)
    target = tmp_path / "old.parquet"
    write_raw_agg_trades(target, iter_agg_trade_csv_batches(csv_path), source_zip_sha256="0" * 64)
    return target


def _sidecar_file(root: Path, sidecar: Sidecar) -> Path:
    return sidecar_path(root / "index", sidecar.object_path)


def test_trade_path_parts_rejects_other_shapes() -> None:
    with pytest.raises(DataIntegrityError):
        proof.trade_path_parts("aggTrades/BTCUSDT/2024-01.parquet")


def test_null_transact_time_raises(tmp_path: Path) -> None:
    target = tmp_path / "null.parquet"
    pq.write_table(pa.table({"transact_time": pa.array([START_MS, None], type=pa.int64())}), target)
    with pytest.raises(DataIntegrityError):
        proof._utc_days(target)


def test_verbatim_zip_source_is_extracted_and_proven(tmp_path: Path) -> None:
    csv = _csv([START_MS + 3_600_000 * hour for hour in range(3)])
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("BTCUSDT-aggTrades-2024-01.csv", csv)
    zip_bytes = buffer.getvalue()
    root = tmp_path / "mirror"
    object_path = "objects/aggTrades/2024-01/verbatim.parquet"
    target = root / object_path
    target.parent.mkdir(parents=True)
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
    write_sidecar(_sidecar_file(root, sidecar), sidecar)
    old = _old(tmp_path, csv)

    result = proof.prove_trade_file(
        old, "aggTrades/BTCUSDT/202401.parquet", [sidecar], lambda sc: root / sc.object_path, tmp_path / "w"
    )

    assert result.equal is True
    assert result.reason is None


def test_day_without_old_rows_is_skipped(tmp_path: Path) -> None:
    root = tmp_path / "mirror"
    day_one = [START_MS + 3_600_000 * hour for hour in range(2)]
    day_two = [START_MS + 86_400_000 + 3_600_000 * hour for hour in range(2)]
    sidecars = []
    for period, times, key, created in (
        ("2024-01-01", day_one, "k1", "2024-02-01T00:00:00+00:00"),
        ("2024-01-02", day_two, "k2", "2024-02-02T00:00:00+00:00"),
    ):
        sidecars.append(_build_columnar(root, period, times, key, created))
    old = _old(tmp_path, _csv(day_two))

    result = proof.prove_trade_file(
        old, "aggTrades/BTCUSDT/202401.parquet", sidecars, lambda sc: root / sc.object_path, tmp_path / "w"
    )

    assert result.equal is True
    assert len(result.mirror_objects) == 2


def _build_columnar(root: Path, period: str, times: list[int], key: str, created: str) -> Sidecar:
    from src.market_data.mirror.codec import MirrorObjectWriter, encode_source, inspect_csv
    from src.market_data.mirror.datasets import MIRROR_DATASET_SPECS

    dataset = MIRROR_DATASET_SPECS["aggTrades"]
    csv = _csv(times)
    object_path = f"objects/aggTrades/2024-01/{period}.parquet"
    target = root / object_path
    target.parent.mkdir(parents=True, exist_ok=True)
    writer = MirrorObjectWriter(target, dataset)
    layout = inspect_csv(lambda: io.BytesIO(csv), dataset)
    for table in encode_source(lambda: io.BytesIO(csv), dataset, layout, symbol="BTCUSDT", source_index=0, first_block=0):
        writer.append(table)
    writer.close()
    md5, sha = file_digests(target)
    sidecar = Sidecar(
        format_version=1,
        dataset="aggTrades",
        month="2024-01",
        object_path=object_path,
        object_bytes=target.stat().st_size,
        object_md5=md5,
        object_sha256=sha,
        created_at=created,
        sources=(
            SourceRecord(
                key=key,
                etag=f"e-{key}",
                zip_sha256=hashlib.sha256(csv).hexdigest(),
                symbol="BTCUSDT",
                period=period,
                source_index=0,
                storage="columnar",
                layout=layout,
            ),
        ),
    )
    write_sidecar(_sidecar_file(root, sidecar), sidecar)
    return sidecar


def test_malformed_trade_ledger_line_raises(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text('{"path": "aggTrades/BTCUSDT/202401.parquet"}\n', encoding="utf-8")
    with pytest.raises(DataIntegrityError):
        proof.read_trade_ledger(ledger)


def test_index_listing_rejects_duplicates() -> None:
    entry = RemoteEntry("index/x.json.zst", 1, "a" * 32)
    with pytest.raises(DataIntegrityError):
        cleanup._index_listing([entry, entry])


def test_index_listing_mirror_tolerates_identical_duplicates_only() -> None:
    entry = RemoteEntry("objects/x.parquet", 1, "a" * 32)
    assert cleanup._index_listing([entry, entry], allow_identical=True) == {entry.path: entry}
    with pytest.raises(DataIntegrityError):
        cleanup._index_listing([entry, RemoteEntry(entry.path, 1, "b" * 32)], allow_identical=True)
    no_md5 = RemoteEntry("objects/y.parquet", 1, None)
    with pytest.raises(DataIntegrityError):
        cleanup._index_listing([no_md5, no_md5], allow_identical=True)


def test_malformed_manifest_bytes_raise() -> None:
    with pytest.raises(DataIntegrityError):
        cleanup.read_manifest(b'{"created_at": "x"}')


def test_list_remote_root_failure_raises() -> None:
    def failing(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 1, "", "boom")

    with pytest.raises(RuntimeError, match="rclone lsjson failed"):
        cleanup.list_remote_root("rclone", cleanup.CLEANUP_REMOTE_ROOT, runner=failing)


# ---- plan branches -------------------------------------------------------

def _coverage(dataset: str, symbol: str, contents: list[str | None], day: date = date(2026, 1, 1)) -> CoverageRow:
    return CoverageRow(
        dataset=dataset,
        symbol=symbol,
        day=day,
        status="ok",
        raw_sha256="r" * 64,
        rows=1,
        recorded_at=pd.Timestamp("2026-12-01", tz="UTC"),
        detail=None,
        raw_sha256_content=contents[-1] if contents else None,
        raw_tier=True,
    )


def _metrics_sidecar(object_bytes: int = 100, csv_sha: str = CONTENT) -> Sidecar:
    object_path = "objects/metrics/2026-01/BTCUSDT-2026-01-01.parquet"
    return Sidecar(
        format_version=1,
        dataset="metrics",
        month="2026-01",
        object_path=object_path,
        object_bytes=object_bytes,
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
                layout=SourceLayout(header_line=None, trailing_newline=True, csv_sha256=csv_sha, csv_bytes=10),
            ),
        ),
    )


def _mirror_listing(sidecar: Sidecar) -> list[RemoteEntry]:
    return [
        RemoteEntry(sidecar.object_path, sidecar.object_bytes, sidecar.object_md5),
        RemoteEntry("index/metrics/2026-01/BTCUSDT-2026-01-01.json.zst", 50, "d" * 32),
    ]


METRICS_ENTRY = RemoteEntry("metrics/BTCUSDT/2026-01-01.csv.zst", 100, "1" * 32)


def _plan(**overrides: object) -> cleanup.CleanupManifest:
    sidecar = overrides.pop("sidecar", _metrics_sidecar())  # type: ignore[assignment]
    args: dict[str, object] = {
        "old_files": [METRICS_ENTRY],
        "coverage": {"metrics": (_coverage("metrics", "BTCUSDT", [CONTENT]),), "bookDepth": (), "aggTrades": ()},
        "mirror_sidecars": [sidecar],
        "mirror_remote": _mirror_listing(sidecar),  # type: ignore[arg-type]
        "trade_proofs": [],
        "now": NOW,
    }
    args.update(overrides)
    return cleanup.plan_cleanup(**args)  # type: ignore[arg-type]


def test_plan_happy_path_is_candidate() -> None:
    manifest = _plan()
    assert [c.path for c in manifest.candidates] == [METRICS_ENTRY.path]


def test_coverage_without_content_is_no_coverage() -> None:
    coverage = {"metrics": (_coverage("metrics", "BTCUSDT", []),), "bookDepth": (), "aggTrades": ()}
    assert dict(_plan(coverage=coverage).kept) == {METRICS_ENTRY.path: "no_coverage"}


def test_size_mismatch_against_listing_is_mirror_unverified() -> None:
    sidecar = _metrics_sidecar(object_bytes=101)
    listing = [RemoteEntry(sidecar.object_path, 100, sidecar.object_md5), RemoteEntry("index/metrics/2026-01/BTCUSDT-2026-01-01.json.zst", 50, "d" * 32)]
    manifest = _plan(sidecar=sidecar, mirror_remote=listing)
    assert dict(manifest.kept) == {METRICS_ENTRY.path: "mirror_unverified"}


def test_trade_proof_with_unknown_object_is_mirror_unverified() -> None:
    entry = RemoteEntry("aggTrades/BTCUSDT/202601.parquet", 10, "e" * 32)
    proof_row = proof.TradeProof(
        path=entry.path,
        old_size=10,
        old_md5="e" * 32,
        equal=True,
        reason=None,
        rows=1,
        mirror_objects=(("objects/aggTrades/2026-01/missing.parquet", "f" * 32),),
    )
    manifest = _plan(old_files=[entry], trade_proofs=[proof_row])
    assert dict(manifest.kept) == {entry.path: "mirror_unverified"}


def test_coverage_dataset_mismatch_raises() -> None:
    wrong = _coverage("bookDepth", "BTCUSDT", [CONTENT])
    with pytest.raises(DataIntegrityError):
        _plan(coverage={"metrics": (wrong,), "bookDepth": (), "aggTrades": ()})


def test_duplicate_mirror_object_raises() -> None:
    sidecar = _metrics_sidecar()
    with pytest.raises(DataIntegrityError):
        _plan(mirror_sidecars=[sidecar, sidecar])
