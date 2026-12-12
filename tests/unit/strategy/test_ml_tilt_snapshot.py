from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from src.common.errors import DataIntegrityError
from src.strategy.ml_tilt import member_rank_features
from src.strategy.ml_tilt_snapshot import snapshot_member_rank_features
from src.strategy.store import EXAMPLE_STORE_ROOT, MlTiltValues, ml_tilt_values
from src.strategy.targets import FLOW_MOM_TOP20, FeatureMember, StrategySpec

_ML_MEMBERS = ("flow_imb_168h", "flow_imb_720h", "xs_mom_336h", "xs_idio_mom_336h", "mom3_skew_168h")
_SYMBOLS = tuple(f"S{i:02d}" for i in range(8))
_CENSUS = (*_SYMBOLS, "S99")
_N_BARS = 120 * 24
_N_DAYS = 120
_FALLBACK = "lowvol_168h"


def _values() -> MlTiltValues:
    base = ml_tilt_values(EXAMPLE_STORE_ROOT)
    assert base is not None
    return dataclasses.replace(base, feature_breadth=3)


def _strategy(*extra: str) -> StrategySpec:
    names = (*_ML_MEMBERS, *extra)
    return dataclasses.replace(
        FLOW_MOM_TOP20, strategy_id="snapshot_test", members=tuple(FeatureMember(n, 1) for n in names)
    )


def _inputs(seed: int = 11) -> dict[str, object]:
    idx = pd.date_range("2021-01-01", periods=_N_BARS, freq="h", tz="UTC")
    cols = list(_SYMBOLS)
    rng = np.random.default_rng(seed)
    walk = np.cumsum(rng.normal(0.0, 0.003, (_N_BARS, len(cols))), axis=0)
    close = pd.DataFrame(np.exp(walk) * 100.0, index=idx, columns=cols)
    close.iloc[:500, cols.index("S06")] = np.nan
    close.iloc[800:830, cols.index("S03")] = np.nan
    qv = pd.DataFrame(rng.uniform(1e5, 5e5, (_N_BARS, len(cols))), index=idx, columns=cols).where(close.notna())
    taker = qv * pd.DataFrame(rng.uniform(0.4, 0.6, (_N_BARS, len(cols))), index=idx, columns=cols)
    available = pd.DataFrame(
        np.broadcast_to((idx + pd.Timedelta(hours=1)).to_numpy()[:, None], (_N_BARS, len(cols))),
        index=idx, columns=cols,
    )
    daily_idx = pd.date_range("2021-01-01", periods=_N_DAYS, freq="D", tz="UTC")
    daily_close = pd.DataFrame(100.0, index=daily_idx, columns=list(_CENSUS))
    daily_qv = pd.DataFrame(5_000_000.0, index=daily_idx, columns=list(_CENSUS))
    return {
        "panels": {"close": close, "quote_vol": qv, "taker_buy_quote": taker},
        "available": available,
        "daily_close": daily_close,
        "daily_qv": daily_qv,
        "market": close.reindex(columns=list(_CENSUS)),
    }


def _run_both(strategy: StrategySpec, census: tuple[str, ...] = _CENSUS, column_block: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = _inputs()
    kwargs = {"market_close": d["market"], "strategy": strategy, "values": _values()}
    expected = member_rank_features(d["panels"], d["available"], d["daily_close"], d["daily_qv"], census, **kwargs)
    actual = snapshot_member_rank_features(
        d["panels"], d["available"], d["daily_close"], d["daily_qv"], census, column_block=column_block, **kwargs
    )
    return actual, expected


def _assert_bit_identical(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert np.array_equal(actual.isna().to_numpy(), expected.isna().to_numpy())


def test_snapshot_features_bit_identical_to_member_rank_features() -> None:
    actual, expected = _run_both(_strategy())
    assert actual.notna().to_numpy().any()
    _assert_bit_identical(actual, expected)


def test_block_size_does_not_change_features() -> None:
    reference, _ = _run_both(_strategy(), column_block=3)
    for block in (1, len(_CENSUS) + 5):
        actual, _ = _run_both(_strategy(), column_block=block)
        _assert_bit_identical(actual, reference)


def test_row_demeaned_momentum_members_match() -> None:
    actual, expected = _run_both(_strategy("xs_mom_720h"))
    _assert_bit_identical(actual, expected)


def test_fallback_member_matches() -> None:
    actual, expected = _run_both(_strategy(_FALLBACK))
    _assert_bit_identical(actual, expected)


def test_census_symbol_missing_from_panels_is_nan() -> None:
    actual, expected = _run_both(_strategy())
    absent = actual.index.get_level_values("symbol") == "S99"
    assert not actual[absent].notna().to_numpy().any()
    _assert_bit_identical(actual, expected)


def test_misaligned_panels_raise() -> None:
    d = _inputs()
    panels = dict(d["panels"])
    panels["quote_vol"] = panels["quote_vol"].iloc[:-1]
    with pytest.raises(DataIntegrityError):
        snapshot_member_rank_features(
            panels, d["available"], d["daily_close"], d["daily_qv"], _CENSUS,
            market_close=d["market"], strategy=_strategy(), values=_values(),
        )


def test_invalid_column_block_raises() -> None:
    d = _inputs()
    with pytest.raises(ValueError, match="column_block"):
        snapshot_member_rank_features(
            d["panels"], d["available"], d["daily_close"], d["daily_qv"], _CENSUS,
            market_close=d["market"], strategy=_strategy(), values=_values(), column_block=0,
        )


def test_unregistered_member_raises() -> None:
    d = _inputs()
    with pytest.raises(ValueError, match="unregistered"):
        snapshot_member_rank_features(
            d["panels"], d["available"], d["daily_close"], d["daily_qv"], _CENSUS,
            market_close=d["market"], strategy=_strategy("no_such_feature"), values=_values(),
        )


@pytest.mark.parametrize("case", ["missing_panel", "available_misaligned", "market_misaligned"])
def test_source_plane_mismatches_raise(case: str) -> None:
    d = _inputs()
    panels = dict(d["panels"])
    available, market = d["available"], d["market"]
    if case == "missing_panel":
        del panels["taker_buy_quote"]
    elif case == "available_misaligned":
        available = available.iloc[:-1]
    else:
        market = market.iloc[:-1]
    with pytest.raises(DataIntegrityError):
        snapshot_member_rank_features(
            panels, available, d["daily_close"], d["daily_qv"], _CENSUS,
            market_close=market, strategy=_strategy(), values=_values(),
        )
