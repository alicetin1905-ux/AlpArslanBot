"""Bundles the data sources the agents may use."""
from __future__ import annotations

from dataclasses import dataclass

from .binance import BinanceFuturesData
from .news import NewsData
from .sentiment import FearGreedData


@dataclass
class DataHub:
    market: BinanceFuturesData
    sentiment: FearGreedData
    news: NewsData | None = None

    @classmethod
    def from_config(cls, cfg: dict) -> "DataHub":
        b = cfg["binance"]
        news_cfg = cfg["agents"].get("sentiment", {}).get("news", {})
        news = None
        if news_cfg.get("enabled", True):
            news = NewsData(feeds=news_cfg.get("feeds"), timeout=b["timeout"],
                            cache_ttl=float(news_cfg.get("cache_minutes", 5)) * 60)
        return cls(
            market=BinanceFuturesData(base_url=b["base_url"], timeout=b["timeout"]),
            sentiment=FearGreedData(timeout=b["timeout"]),
            news=news,
        )
