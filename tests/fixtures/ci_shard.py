"""Deterministic test sharding for parallel CI runners.

CI sets ``CI_TEST_SHARD=<index>/<total>`` on each matrix runner; every collected test belongs to
exactly one shard, chosen by a stable CRC32 of its node id, so the shards together run the full
suite exactly once. Unset means the whole suite runs (local and verify.py runs).
"""

from __future__ import annotations

import zlib

SHARD_ENV = "CI_TEST_SHARD"


def parse_shard(spec: str) -> tuple[int, int]:
    """Parse ``"<index>/<total>"``; malformed or out-of-range specs fail loudly."""
    index_text, sep, total_text = spec.partition("/")
    if not sep or not index_text.isdigit() or not total_text.isdigit():
        raise ValueError(f"{SHARD_ENV} must look like '<index>/<total>', got {spec!r}")
    index, total = int(index_text), int(total_text)
    if total < 1 or not 0 <= index < total:
        raise ValueError(f"{SHARD_ENV} index must satisfy 0 <= index < total, got {spec!r}")
    return index, total


def in_shard(nodeid: str, index: int, total: int) -> bool:
    """Whether ``nodeid`` belongs to shard ``index`` of ``total`` (stable across processes)."""
    return zlib.crc32(nodeid.encode("utf-8")) % total == index
