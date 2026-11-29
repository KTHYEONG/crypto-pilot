from __future__ import annotations

import dataclasses

import pytest

from src.market_data.mirror.datasets import (
    DAILY_CUTOVER_MONTH,
    MIRROR_DATASET_SPECS,
    MIRROR_DEFAULT_DATASETS,
)


def test_default_datasets_include_all_in_spec_order() -> None:
    assert tuple(MIRROR_DATASET_SPECS) == MIRROR_DEFAULT_DATASETS
    assert MIRROR_DEFAULT_DATASETS[-1] == "aggTrades"


def test_cutover_only_on_monthly_kline_and_trade_datasets() -> None:
    cutover = {name for name, spec in MIRROR_DATASET_SPECS.items() if spec.daily_from is not None}
    assert cutover == {"klines", "markPriceKlines", "indexPriceKlines", "premiumIndexKlines", "aggTrades"}
    for name in cutover:
        spec = MIRROR_DATASET_SPECS[name]
        assert spec.daily_from == DAILY_CUTOVER_MONTH
        assert spec.daily_root == f"data/futures/um/daily/{name}/"
    for name in ("fundingRate", "metrics", "bookDepth"):
        assert MIRROR_DATASET_SPECS[name].daily_root is None
    with pytest.raises(ValueError, match="daily_from"):
        dataclasses.replace(MIRROR_DATASET_SPECS["bookDepth"], daily_from=DAILY_CUTOVER_MONTH)


def test_bucket_roots_follow_cadence_and_name() -> None:
    for name, spec in MIRROR_DATASET_SPECS.items():
        assert spec.name == name
        assert spec.bucket_root == f"data/futures/um/{spec.cadence}/{name}/"
        assert spec.bucket_root.endswith("/")


def test_kline_families_use_one_minute_infix() -> None:
    for name in ("klines", "markPriceKlines", "indexPriceKlines", "premiumIndexKlines"):
        assert MIRROR_DATASET_SPECS[name].key_infix == "1m/"
    assert MIRROR_DATASET_SPECS["metrics"].key_infix == ""


def test_only_aggtrades_is_residual_and_text_columns_exist() -> None:
    residual = [name for name, spec in MIRROR_DATASET_SPECS.items() if spec.id_residual]
    assert residual == ["aggTrades"]
    for spec in MIRROR_DATASET_SPECS.values():
        assert spec.text_columns <= set(spec.columns)
