"""Crypto Fear & Greed index (alternative.me)."""
from __future__ import annotations

import time

import requests


class FearGreedData:
    URL = "https://api.alternative.me/fng/"

    def __init__(self, timeout: float = 10, cache_ttl: float = 600,
                 session: requests.Session | None = None):
        self.timeout = timeout
        self.cache_ttl = cache_ttl
        self.session = session or requests.Session()
        self._cache: tuple[float, list[int]] | None = None

    def fear_greed(self, limit: int = 8) -> list[int]:
        """Most recent value first."""
        now = time.monotonic()
        if self._cache and now - self._cache[0] < self.cache_ttl and len(self._cache[1]) >= limit:
            return self._cache[1][:limit]
        resp = self.session.get(self.URL, params={"limit": limit}, timeout=self.timeout)
        resp.raise_for_status()
        values = [int(d["value"]) for d in resp.json()["data"]]
        self._cache = (now, values)
        return values
