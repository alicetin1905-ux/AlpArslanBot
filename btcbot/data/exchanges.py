"""Other perpetual-futures exchanges + Binance spot (public data, no API keys).

Used to look beyond Binance alone: funding and open interest on OKX/Bybit,
realized liquidations (OKX) and spot taker flow (Binance spot).
"""
from __future__ import annotations

import time
from typing import Any

import pandas as pd
import requests

from ..data.binance import KLINE_COLUMNS


class _Http:
    def __init__(self, base_url: str, timeout: float = 10, cache_ttl: float = 30,
                 session: requests.Session | None = None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.cache_ttl = cache_ttl
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = "Mozilla/5.0 (compatible; btcbot/0.1)"
        self._cache: dict[tuple, tuple[float, Any]] = {}

    def get(self, path: str, params: dict | None = None) -> Any:
        key = (path, tuple(sorted((params or {}).items())))
        hit = self._cache.get(key)
        now = time.monotonic()
        if hit and now - hit[0] < self.cache_ttl:
            return hit[1]
        resp = self.session.get(self.base_url + path, params=params, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        self._cache[key] = (now, data)
        return data


class OkxPerp(_Http):
    name = "okx"
    PERIODS = {"5m": "5m", "15m": "15m", "1h": "1H", "4h": "4H", "1d": "1D"}

    def __init__(self, inst_id: str = "BTC-USDT-SWAP", **kw):
        super().__init__("https://www.okx.com", **kw)
        self.inst_id = inst_id
        self.ct_val = 0.01   # BTC per contract for BTC-USDT-SWAP

    def _data(self, path: str, params: dict) -> list:
        d = self.get(path, params)
        if str(d.get("code")) != "0":
            raise RuntimeError(f"OKX error {d.get('code')}: {d.get('msg')}")
        return d["data"]

    def funding_rate(self) -> float:
        return float(self._data("/api/v5/public/funding-rate", {"instId": self.inst_id})[0]["fundingRate"])

    def open_interest_hist(self, period: str = "1h", limit: int = 100) -> pd.DataFrame:
        rows = self._data("/api/v5/rubik/stat/contracts/open-interest-history",
                          {"instId": self.inst_id, "period": self.PERIODS[period], "limit": min(limit, 100)})
        df = pd.DataFrame([(int(r[0]), float(r[2])) for r in rows], columns=["timestamp", "oi"])
        return df.sort_values("timestamp").reset_index(drop=True)

    def liquidations(self, since_ms: int, max_pages: int = 5) -> list[dict]:
        """Filled liquidation orders since `since_ms`: [{ts, side: 'long'|'short', btc, price}]."""
        out: list[dict] = []
        after = None
        for _ in range(max_pages):
            params = {"instType": "SWAP", "uly": self.inst_id.rsplit("-", 1)[0], "state": "filled",
                      "limit": 100}
            if after:
                params["after"] = after
            data = self._data("/api/v5/public/liquidation-orders", params)
            details = data[0]["details"] if data else []
            if not details:
                break
            for d in details:
                ts = int(d["ts"])
                if ts >= since_ms:
                    out.append({"ts": ts, "side": d["posSide"], "btc": float(d["sz"]) * self.ct_val,
                                "price": float(d["bkPx"])})
            oldest = min(int(d["ts"]) for d in details)
            if oldest < since_ms:
                break
            after = oldest
        return out


class BybitPerp(_Http):
    name = "bybit"
    PERIODS = {"5m": "5min", "15m": "15min", "1h": "1h", "4h": "4h", "1d": "1d"}

    def __init__(self, symbol: str = "BTCUSDT", **kw):
        super().__init__("https://api.bybit.com", **kw)
        self.symbol = symbol

    def _result(self, path: str, params: dict) -> dict:
        d = self.get(path, params)
        if d.get("retCode") != 0:
            raise RuntimeError(f"Bybit error {d.get('retCode')}: {d.get('retMsg')}")
        return d["result"]

    def funding_rate(self) -> float:
        r = self._result("/v5/market/tickers", {"category": "linear", "symbol": self.symbol})
        return float(r["list"][0]["fundingRate"])

    def open_interest_hist(self, period: str = "1h", limit: int = 100) -> pd.DataFrame:
        r = self._result("/v5/market/open-interest", {"category": "linear", "symbol": self.symbol,
                                                      "intervalTime": self.PERIODS[period],
                                                      "limit": min(limit, 200)})
        df = pd.DataFrame([(int(x["timestamp"]), float(x["openInterest"])) for x in r["list"]],
                          columns=["timestamp", "oi"])
        return df.sort_values("timestamp").reset_index(drop=True)


class BinanceSpot(_Http):
    """Binance spot klines via the public market-data mirror."""

    def __init__(self, base_url: str = "https://data-api.binance.vision", symbol: str = "BTCUSDT", **kw):
        super().__init__(base_url, **kw)
        self.symbol = symbol

    def klines(self, interval: str, limit: int = 500) -> pd.DataFrame:
        raw = self.get("/api/v3/klines", {"symbol": self.symbol, "interval": interval, "limit": limit})
        df = pd.DataFrame(raw, columns=KLINE_COLUMNS)
        for col in ("open", "high", "low", "close", "volume", "quote_volume",
                    "taker_buy_base", "taker_buy_quote"):
            df[col] = df[col].astype(float)
        df["open_time"] = df["open_time"].astype("int64")
        df["close_time"] = df["close_time"].astype("int64")
        return df.drop(columns=["ignore"])


class CoinbaseSpot(_Http):
    """Coinbase Exchange BTC-USD candles (US spot demand)."""

    GRANULARITY = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "6h": 21600, "1d": 86400}

    def __init__(self, product: str = "BTC-USD", **kw):
        super().__init__("https://api.exchange.coinbase.com", **kw)
        self.product = product

    def candles(self, interval: str = "15m") -> pd.DataFrame:
        """Up to 300 candles, oldest first. Columns: open_time (ms), low, high, open, close, volume."""
        raw = self.get(f"/products/{self.product}/candles", {"granularity": self.GRANULARITY[interval]})
        df = pd.DataFrame(raw, columns=["time", "low", "high", "open", "close", "volume"])
        df["open_time"] = df["time"].astype("int64") * 1000
        return df.drop(columns=["time"]).sort_values("open_time").reset_index(drop=True)


class DeribitOptions(_Http):
    """Deribit BTC options: book summaries and the DVOL volatility index."""

    def __init__(self, currency: str = "BTC", **kw):
        super().__init__("https://www.deribit.com", **kw)
        self.currency = currency

    def book_summary(self) -> list[dict]:
        d = self.get("/api/v2/public/get_book_summary_by_currency",
                     {"currency": self.currency, "kind": "option"})
        return d["result"]

    def dvol(self, start_ms: int, end_ms: int, resolution: int = 3600) -> pd.DataFrame:
        d = self.get("/api/v2/public/get_volatility_index_data",
                     {"currency": self.currency, "start_timestamp": start_ms, "end_timestamp": end_ms,
                      "resolution": resolution})
        df = pd.DataFrame(d["result"]["data"], columns=["timestamp", "open", "high", "low", "close"])
        return df.sort_values("timestamp").reset_index(drop=True)
