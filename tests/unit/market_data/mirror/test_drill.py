# ruff: noqa: S311 - seeded sampling in the drill planner, not security
from __future__ import annotations

import random
from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.common.errors import DataIntegrityError
from src.market_data.mirror import build as build_mod
from src.market_data.mirror.confirm import restore_source
from src.market_data.mirror.config import MirrorConfig
from src.market_data.mirror.drill import plan_drill
from src.market_data.mirror.index import load_index, sidecar_path
from tests.unit.market_data.mirror.conftest import FakeVision, zip_of

NOW = datetime(2024, 3, 2, 12, tzinfo=UTC)
PREFIX = "data/futures/um/daily/bookDepth/"
HEADER = b"timestamp,percentage,depth,notional\n"
GOOD_CSV = HEADER + b"2024-01-01 00:00:00,-5.00,1234.5,5678.9\n2024-01-01 00:00:01,-4.00,1.0,2.0"
CRLF_CSV = HEADER.replace(b"\n", b"\r\n") + b"2024-01-01 00:00:00,-5.00,1.0,2.0\r\n"
BTC_KEY = f"{PREFIX}BTCUSDT/BTCUSDT-bookDepth-2024-01-01.zip"
ETH_KEY = f"{PREFIX}ETHUSDT/ETHUSDT-bookDepth-2024-01-01.zip"


def _config(root: Path) -> MirrorConfig:
    return MirrorConfig(
        root=root,
        datasets=("bookDepth",),
        close_grace_days=0,
        drive_free_floor_gib=1,
        local_free_floor_gib=1,
    )


@pytest.fixture
def built(fake_vision: FakeVision, tmp_path: Path) -> MirrorConfig:
    config = _config(tmp_path / "m")
    fake_vision.put(BTC_KEY, zip_of(GOOD_CSV))
    fake_vision.put(ETH_KEY, zip_of(CRLF_CSV))
    build_mod.build_chunk(fake_vision, config, remote_bytes=0, drive_free_bytes=10**15, now=NOW, deadline=None)
    return config


def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _group(sidecar: str) -> str:
    parts = sidecar.split("/")
    return "verbatim/bookDepth" if parts[1] == "verbatim" else parts[1]


def _sizes(config: MirrorConfig) -> dict[str, int]:
    """Object plus restored bytes per storage kind, from the real sidecars."""
    out: dict[str, int] = {}
    for sidecar in load_index(config.outbox_index_dir, "bookDepth"):
        storage = sidecar.sources[0].storage
        layout = sidecar.sources[0].layout
        restored = layout.csv_bytes if layout is not None else sidecar.object_bytes
        out[storage] = sidecar.object_bytes + restored
    return out


def test_plan_respects_byte_cap(built: MirrorConfig) -> None:
    sizes = _sizes(built)
    cap = max(sizes.values())
    picks = plan_drill(built.outbox_index_dir, max_bytes=cap, per_group=5, rng=random.Random(1), max_attempts=50)
    assert picks
    assert all(pick.object_bytes + pick.restored_bytes <= cap for pick in picks)
    assert plan_drill(built.outbox_index_dir, max_bytes=1, per_group=1, rng=random.Random(1), max_attempts=50) == ()


def test_plan_covers_each_group(built: MirrorConfig) -> None:
    picks = plan_drill(
        built.outbox_index_dir, max_bytes=10**12, per_group=1, rng=random.Random(7), max_attempts=50
    )
    assert sorted(_group(pick.sidecar) for pick in picks) == ["bookDepth", "verbatim/bookDepth"]
    assert all(pick.sidecar.startswith("index/") for pick in picks)


def test_plan_skips_group_without_fit(built: MirrorConfig) -> None:
    sizes = _sizes(built)
    assert sizes["columnar"] != sizes["verbatim"]
    cap = min(sizes.values())
    picks = plan_drill(built.outbox_index_dir, max_bytes=cap, per_group=1, rng=random.Random(3), max_attempts=50)
    smaller = min(sizes, key=sizes.__getitem__)
    expected = "verbatim/bookDepth" if smaller == "verbatim" else "bookDepth"
    assert [_group(pick.sidecar) for pick in picks] == [expected]


def test_plan_deterministic_for_seed(built: MirrorConfig) -> None:
    first = plan_drill(built.outbox_index_dir, max_bytes=10**12, per_group=2, rng=random.Random(42), max_attempts=50)
    second = plan_drill(built.outbox_index_dir, max_bytes=10**12, per_group=2, rng=random.Random(42), max_attempts=50)
    assert first == second


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_bytes": 0, "per_group": 1, "max_attempts": 1},
        {"max_bytes": 1, "per_group": 0, "max_attempts": 1},
        {"max_bytes": 1, "per_group": 1, "max_attempts": 0},
    ],
)
def test_plan_rejects_bad_args(built: MirrorConfig, kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="must be"):
        plan_drill(built.outbox_index_dir, rng=random.Random(0), **kwargs)


def test_plan_malformed_sidecar_raises(tmp_path: Path) -> None:
    group = tmp_path / "index" / "bookDepth" / "2024-01"
    group.mkdir(parents=True)
    (group / "bad.json.zst").write_bytes(b"not a sidecar")
    with pytest.raises(DataIntegrityError):
        plan_drill(tmp_path / "index", max_bytes=10**9, per_group=1, rng=random.Random(0), max_attempts=5)


def test_plan_pick_restores_roundtrip(built: MirrorConfig, tmp_path: Path) -> None:
    picks = plan_drill(built.outbox_index_dir, max_bytes=10**12, per_group=1, rng=random.Random(9), max_attempts=50)
    pick = picks[0]
    sidecar = sidecar_path(built.outbox_index_dir, pick.object_path)
    object_file = built.outbox_objects_dir / pick.object_path[len("objects/") :]
    out = tmp_path / "restored.bin"
    restored = restore_source(sidecar, object_file, pick.key, out, etag=pick.etag)
    assert out.stat().st_size == pick.restored_bytes
    assert restored.sha256 == _sha(out)
    assert not out.with_name(out.name + ".tmp").exists()


def test_cli_drill_plan_outputs_jsonl_and_exit1_on_empty(built: MirrorConfig, tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    import json
    import shutil

    from src.cli.main import build_root_parser

    shutil.copytree(built.outbox_index_dir, built.root / "index")
    argv = ["archive", "mirror", "drill-plan", "--root", str(built.root), "--max-bytes", str(10**12), "--seed", "5"]
    args = build_root_parser(argv).parse_args(argv)
    args.handler(args)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    for line in lines:
        assert set(json.loads(line)) == {"sidecar", "object_path", "key", "etag", "object_bytes", "restored_bytes"}

    empty = ["archive", "mirror", "drill-plan", "--root", str(tmp_path / "empty"), "--max-bytes", "10"]
    empty_args = build_root_parser(empty).parse_args(empty)
    with pytest.raises(SystemExit) as exc:
        empty_args.handler(empty_args)
    assert exc.value.code == 1


def test_plan_empty_sources_sidecar_raises(built: MirrorConfig, tmp_path: Path) -> None:
    import dataclasses
    import shutil

    from src.market_data.mirror.index import write_sidecar

    index = tmp_path / "index"
    shutil.copytree(built.outbox_index_dir, index)
    template = load_index(index, "bookDepth")[0]
    write_sidecar(index / "bookDepth" / "2024-01" / "empty.json.zst", dataclasses.replace(template, sources=()))
    with pytest.raises(DataIntegrityError):
        plan_drill(index, max_bytes=10**12, per_group=2, rng=random.Random(0), max_attempts=50)


def test_plan_stops_at_attempt_cap_within_group(built: MirrorConfig, tmp_path: Path) -> None:
    import shutil

    index = tmp_path / "index"
    shutil.copytree(built.outbox_index_dir, index)
    columnar = next(p for p in (index / "bookDepth").rglob("*.json.zst"))
    shutil.copy(columnar, columnar.with_name("twin.json.zst"))
    picks = plan_drill(index, max_bytes=10**12, per_group=1, rng=random.Random(4), max_attempts=1)
    assert sorted(_group(pick.sidecar) for pick in picks) == ["bookDepth", "verbatim/bookDepth"]
