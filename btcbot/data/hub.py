"""Bundles the data sources the agents may use."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .binance import BinanceFuturesData
from .news import NewsData
from .sentiment import FearGreedData


def _now_ms() -> int:
    return int(time.time() * 1000)


@dataclass
class DataHub:
    market: BinanceFuturesData
    sentiment: FearGreedData
    news: NewsData | None = None
    # optional extra sources (None = agent/part disabled)
    spot: Any = None             # Binance spot klines (spot vs perp CVD)
    exchanges: list = field(default_factory=list)   # other perp exchanges (OKX, Bybit)
    coinbase: Any = None         # Coinbase BTC-USD (premium)
    options: Any = None          # Deribit options
    liquidation_stream: Any = None  # realized liquidations (websocket)
    macro: Any = None            # macro event calendar
    news_classifier: Any = None  # optional LLM headline classifier
    clock: Callable[[], int] = _now_ms

    def now_ms(self) -> int:
        return int(self.clock())

    @classmethod
    def from_config(cls, cfg: dict) -> "DataHub":
        from .sources import build_optional_sources   # noqa: WPS433 (avoid import cycle)

        b = cfg["binance"]
        news_cfg = cfg["agents"].get("sentiment", {}).get("news", {})
        news = None
        if news_cfg.get("enabled", True):
            news = NewsData(feeds=news_cfg.get("feeds"), timeout=b["timeout"],
                            cache_ttl=float(news_cfg.get("cache_minutes", 5)) * 60)
        hub = cls(
            market=BinanceFuturesData(base_url=b["base_url"], timeout=b["timeout"]),
            sentiment=FearGreedData(timeout=b["timeout"]),
            news=news,
        )
        build_optional_sources(hub, cfg)
        return hub
