"""Public market data from Binance USDT-M Futures (no API key needed)."""
from __future__ import annotations

import threading
import time
from typing import Any

import pandas as pd
import requests

KLINE_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
]


class BinanceFuturesData:
    """Thin REST client with a short TTL cache so agents can share requests."""

    def __init__(self, base_url: str = "https://fapi.binance.com", timeout: float = 10,
                 cache_ttl: float = 15.0, session: requests.Session | None = None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.cache_ttl = cache_ttl
        self.session = session or requests.Session()
        self._cache: dict[tuple, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ http
    def _get(self, path: str, params: dict | None = None) -> Any:
        key = (path, tuple(sorted((params or {}).items())))
        now = time.monotonic()
        with self._lock:
            hit = self._cache.get(key)
            if hit and now - hit[0] < self.cache_ttl:
                return hit[1]
        resp = self.session.get(self.base_url + path, params=params, timeout=self.timeout)
        if resp.status_code == 451:
            raise RuntimeError("Binance blokkeert deze locatie (HTTP 451). Draai de bot vanaf een "
                               "toegestane locatie/server of pas binance.base_url aan.")
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and "code" in data and data.get("code") not in (0, 200):
            raise RuntimeError(f"Binance error {data.get('code')}: {data.get('msg')}")
        with self._lock:
            self._cache[key] = (now, data)
        return data

    # --------------------------------------------------------------- market
    def klines(self, symbol: str, interval: str, limit: int = 200) -> pd.DataFrame:
        raw = self._get("/fapi/v1/klines", {"symbol": symbol, "interval": interval, "limit": limit})
        df = pd.DataFrame(raw, columns=KLINE_COLUMNS)
        for col in ("open", "high", "low", "close", "volume", "quote_volume",
                    "taker_buy_base", "taker_buy_quote"):
            df[col] = df[col].astype(float)
        df["open_time"] = df["open_time"].astype("int64")
        df["close_time"] = df["close_time"].astype("int64")
        return df.drop(columns=["ignore"])

    def premium_index(self, symbol: str) -> dict:
        d = self._get("/fapi/v1/premiumIndex", {"symbol": symbol})
        return {
            "mark_price": float(d["markPrice"]),
            "index_price": float(d["indexPrice"]),
            "funding_rate": float(d["lastFundingRate"]),
            "next_funding_time": int(d["nextFundingTime"]),
        }

    def premium_klines(self, symbol: str, interval: str = "1h", limit: int = 168) -> pd.DataFrame:
        """Premium index (perp vs spot index) candles: close = premium as a fraction."""
        raw = self._get("/fapi/v1/premiumIndexKlines", {"symbol": symbol, "interval": interval, "limit": limit})
        df = pd.DataFrame(raw, columns=KLINE_COLUMNS)
        for col in ("open", "high", "low", "close"):
            df[col] = df[col].astype(float)
        df["open_time"] = df["open_time"].astype("int64")
        df["close_time"] = df["close_time"].astype("int64")
        return df[["open_time", "open", "high", "low", "close", "close_time"]]

    def funding_history(self, symbol: str, limit: int = 10) -> list[float]:
        raw = self._get("/fapi/v1/fundingRate", {"symbol": symbol, "limit": limit})
        return [float(r["fundingRate"]) for r in raw]

    def open_interest_hist(self, symbol: str, period: str = "1h", limit: int = 30) -> pd.DataFrame:
        raw = self._get("/futures/data/openInterestHist",
                        {"symbol": symbol, "period": period, "limit": limit})
        df = pd.DataFrame(raw)
        df["sumOpenInterest"] = df["sumOpenInterest"].astype(float)
        df["sumOpenInterestValue"] = df["sumOpenInterestValue"].astype(float)
        df["timestamp"] = df["timestamp"].astype("int64")
        return df.sort_values("timestamp").reset_index(drop=True)

    def _ratio(self, path: str, symbol: str, period: str, limit: int) -> pd.DataFrame:
        raw = self._get(path, {"symbol": symbol, "period": period, "limit": limit})
        df = pd.DataFrame(raw)
        df["longShortRatio"] = df["longShortRatio"].astype(float)
        df["timestamp"] = df["timestamp"].astype("int64")
        return df.sort_values("timestamp").reset_index(drop=True)

    def global_long_short_ratio(self, symbol: str, period: str = "1h", limit: int = 30) -> pd.DataFrame:
        return self._ratio("/futures/data/globalLongShortAccountRatio", symbol, period, limit)

    def top_trader_position_ratio(self, symbol: str, period: str = "1h", limit: int = 30) -> pd.DataFrame:
        return self._ratio("/futures/data/topLongShortPositionRatio", symbol, period, limit)

    def depth(self, symbol: str, limit: int = 500) -> dict:
        d = self._get("/fapi/v1/depth", {"symbol": symbol, "limit": limit})
        return {
            "bids": [(float(p), float(q)) for p, q in d["bids"]],
            "asks": [(float(p), float(q)) for p, q in d["asks"]],
        }

    def last_price(self, symbol: str) -> float:
        return self.premium_index(symbol)["mark_price"]
