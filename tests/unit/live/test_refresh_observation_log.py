from __future__ import annotations

import logging
import re

import pandas as pd

from src.live import data_refresh


def test_refresh_summary_line_ends_with_observation_pass_timings(tmp_path, caplog) -> None:
    now = pd.Timestamp("2026-09-01T00:00:00Z")
    ohlcv_dir = tmp_path / "ohlcv" / "1h"
    ohlcv_dir.mkdir(parents=True)
    funding_dir = tmp_path / "funding"
    funding_dir.mkdir()
    for sym in ("AAAUSDT", "BBBUSDT"):
        stamps = [int((now - pd.Timedelta(hours=h)).value // 10**6) for h in range(48)]
        pd.DataFrame({"timestamp": stamps, "close": [1.0] * 48}).to_parquet(ohlcv_dir / f"{sym}.parquet", index=False)
        fstamps = [int((now - pd.Timedelta(hours=8 * k)).value // 10**6) for k in (2, 1, 0)]
        pd.DataFrame({"timestamp": fstamps, "funding_rate": [0.0001] * 3}).to_parquet(funding_dir / f"{sym}.parquet", index=False)

    class _Collector:
        def ensure_ohlcv_data(self, *args, **kwargs):
            raise AssertionError("fresh symbols must not be fetched")

        def ensure_funding_data(self, *args, **kwargs):
            raise AssertionError("fresh symbols must not be fetched")

    caplog.set_level(logging.INFO, logger="src.live.data_refresh")
    report = data_refresh.refresh_live_market_data(
        tmp_path, symbols=["AAAUSDT", "BBBUSDT"], now=now, lookback_days=40, max_workers=2, deadline_s=30.0,
        min_symbols=2, max_fail_fraction=0.15, collector=_Collector(),
    )

    assert report.ok is True
    summary = [r.getMessage() for r in caplog.records if "stage=refresh_live_market_data total=2" in r.getMessage()]
    assert len(summary) == 1
    # Appended at the end: consumers keyed on the existing prefix and fields stay valid.
    assert re.search(r" funding_transition_fetch=\d+ observe_before_s=\d+\.\d observe_after_s=\d+\.\d$", summary[0])
