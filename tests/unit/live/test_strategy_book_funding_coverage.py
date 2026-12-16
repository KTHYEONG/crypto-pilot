"""Invariants of the live unit-proxy funding coverage computation."""


def test_coverage_matches_per_stamp_reference() -> None:
    import pandas as pd

    from src.live.strategy_book import _funding_coverage_ms
    from src.market_data.services.futures_collection import infer_funding_interval_ms

    h = 3600000
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    stamps = [0, 8 * h, 16 * h, 4 * h, 16 * h, 24 * h, 28 * h, 36 * h, 40 * h]
    utc_index = pd.DatetimeIndex(pd.to_datetime(stamps, unit="ms", utc=True))
    series_inputs = [
        pd.Series(0.001, index=utc_index[::-1]),
        pd.Series(0.001, index=utc_index.tz_convert("Asia/Seoul")),
        pd.Series(0.001, index=utc_index.tz_localize(None)),
        pd.Series(0.001, index=utc_index.strftime("%Y-%m-%dT%H:%M:%S").tolist()),
        pd.Series(0.001, index=[*utc_index.strftime("%Y-%m-%d %H:%M:%S")[:4], "not-a-date", "2021-13-45"]),
        pd.Series(0.001, index=utc_index.as_unit("s")),
        pd.Series(0.001, index=utc_index.as_unit("ms")),
    ]
    for series in series_inputs:
        valid = pd.DatetimeIndex(pd.to_datetime(series.index, utc=True, errors="coerce"))
        valid = valid[~valid.isna()]
        millis = [int((stamp - epoch) // pd.Timedelta("1ms")) for stamp in valid]
        expected = (max(millis), infer_funding_interval_ms(millis))
        result = _funding_coverage_ms(series)
        assert result == expected
        assert type(result[0]) is int
        assert type(result[1]) is int


def test_coverage_literal_intervals_and_millisecond_last_settlement() -> None:
    import pandas as pd

    from src.live.strategy_book import _funding_coverage_ms

    h = 3600000
    four_h = pd.Series(0.001, index=pd.DatetimeIndex(pd.to_datetime([0, 4 * h, 8 * h, 16 * h], unit="ms", utc=True)))
    assert _funding_coverage_ms(four_h) == (16 * h, 4 * h)
    eight_h = pd.Series(0.001, index=pd.DatetimeIndex(pd.to_datetime([k * 8 * h for k in range(8)], unit="ms", utc=True)))
    assert _funding_coverage_ms(eight_h) == (56 * h, 8 * h)
    millis = pd.Series(0.001, index=pd.DatetimeIndex(pd.to_datetime([-16 * h, -8 * h, 0, 28_800_123], unit="ms", utc=True)))
    result = _funding_coverage_ms(millis)
    assert result == (28_800_123, 8 * h)
    assert type(result[0]) is int
