"""CI test sharding partitions the suite exactly once across runners."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.fixtures.ci_shard import in_shard, parse_shard

ROOT = Path(__file__).resolve().parents[2]


def test_shards_partition_every_nodeid_exactly_once() -> None:
    nodeids = [f"tests/unit/test_mod_{i}.py::test_case_{j}" for i in range(50) for j in range(20)]
    total = 3
    owners = [[k for k in range(total) if in_shard(nid, k, total)] for nid in nodeids]
    assert all(len(owner) == 1 for owner in owners)
    sizes = [sum(1 for owner in owners if owner == [k]) for k in range(total)]
    assert min(sizes) > len(nodeids) / total * 0.8


def test_single_shard_keeps_everything() -> None:
    assert in_shard("tests/unit/test_x.py::test_y", 0, 1)


@pytest.mark.parametrize("spec", ["", "1", "a/3", "3/3", "-1/3", "0/0", "1/2/3"])
def test_malformed_shard_spec_fails_loudly(spec: str) -> None:
    with pytest.raises(ValueError, match="CI_TEST_SHARD"):
        parse_shard(spec)


def test_valid_shard_spec_parses() -> None:
    assert parse_shard("2/3") == (2, 3)


def test_ci_matrix_covers_every_shard_index() -> None:
    workflow = (ROOT / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8")
    assert "CI_TEST_SHARD: ${{ matrix.shard }}/3" in workflow
    assert "shard: [0, 1, 2]" in workflow
