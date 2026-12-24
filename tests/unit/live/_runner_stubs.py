# ruff: noqa
"""Shared stubs for live runner tests."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pandas as pd

DECISION_TIME = pd.Timestamp("2026-08-24 00:00Z")
NOW = DECISION_TIME + pd.Timedelta(hours=2)


class StubMarketClient:
    def exchange_info(self) -> dict[str, Any]:
        def symbol_entry(symbol: str) -> dict[str, Any]:
            return {
                "symbol": symbol,
                "contractType": "PERPETUAL",
                "quoteAsset": "USDT",
                "status": "TRADING",
                "quantityPrecision": 3,
                "pricePrecision": 2,
                "filters": [
                    {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                    {"filterType": "LOT_SIZE", "stepSize": "0.001", "minQty": "0.001", "maxQty": "100000"},
                    {"filterType": "MIN_NOTIONAL", "minNotional": "1"},
                ],
            }

        return {
            "symbols": [symbol_entry("AAAUSDT"), symbol_entry("BUSDT")],
            "rateLimits": [
                {"rateLimitType": "REQUEST_WEIGHT", "interval": "MINUTE", "intervalNum": 1, "limit": 2400},
                {"rateLimitType": "ORDERS", "interval": "MINUTE", "intervalNum": 1, "limit": 1200},
                {"rateLimitType": "ORDERS", "interval": "SECOND", "intervalNum": 10, "limit": 300},
            ],
        }

    def book_ticker(self, symbol: str) -> dict[str, str]:
        return {"bidPrice": "100.00", "askPrice": "101.00"}

    #: (symbol, minute open) -> price of that minute; every other minute is flat at 100.50.
    minute_prices: dict[tuple[str, pd.Timestamp], str] = {}

    def request(self, method: str, path: str, params=None, *, signed=False) -> Any:
        assert path in ("/fapi/v1/markPriceKlines", "/fapi/v1/klines"), path
        assert not signed
        first = -(-params["startTime"] // 60_000) * 60_000
        rows = []
        for open_ms in range(first, params["endTime"] + 1, 60_000)[: params["limit"]]:
            price = self.minute_prices.get((params["symbol"], pd.Timestamp(open_ms, unit="ms", tz="UTC")), "100.50")
            rows.append([open_ms, price, price, price, price, "1", open_ms + 59_999])
        return rows


class StubOrderClient:
    def request(self, method: str, path: str, params=None, *, signed=False) -> Any:
        if path == "/fapi/v2/account":
            return {
                "totalWalletBalance": "2000",
                "availableBalance": "1900",
                "totalInitialMargin": "10",
                "totalUnrealizedProfit": "0",
                "dualSidePosition": "false",
                "multiAssetsMargin": "false",
            }
        if path == "/fapi/v2/positionRisk":
            return []
        if path == "/fapi/v1/leverageBracket":
            return [{"symbol": symbol, "brackets": [{"bracket": 1, "initialLeverage": 20, "notionalCap": 50000, "notionalFloor": 0, "maintMarginRatio": 0.01, "cum": 0}]} for symbol in ("AAAUSDT", "BUSDT")]
        if path == "/fapi/v1/marginType":
            return {"code": 200, "msg": "success"}
        if path == "/fapi/v1/leverage":
            return {"symbol": params["symbol"], "leverage": params["leverage"], "maxNotionalValue": "50000"}
        raise AssertionError(f"unexpected path {path}")

    def sync_server_time(self) -> None:
        return None

    def open_orders(self) -> list[dict[str, Any]]:
        return []
