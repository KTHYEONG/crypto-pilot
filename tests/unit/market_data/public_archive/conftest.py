from __future__ import annotations

import pytest

from src.market_data.public_archive import catalog

DORMANT_RAW_TIER: tuple[str, ...] = ("aggTrades", "metrics", "bookDepth")


@pytest.fixture
def dormant_raw_tier(monkeypatch: pytest.MonkeyPatch) -> None:
    """Re-enable the dormant raw-tier writers, which are off by default."""
    monkeypatch.setattr(catalog, "RAW_TIER_DATASETS", DORMANT_RAW_TIER)
