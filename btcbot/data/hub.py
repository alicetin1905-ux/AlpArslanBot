"""Bundles the data sources the agents may use."""
from __future__ import annotations

from dataclasses import dataclass

from .binance import BinanceFuturesData
from .sentiment import FearGreedData


@dataclass
class DataHub:
    market: BinanceFuturesData
    sentiment: FearGreedData

    @classmethod
    def from_config(cls, cfg: dict) -> "DataHub":
        b = cfg["binance"]
        return cls(
            market=BinanceFuturesData(base_url=b["base_url"], timeout=b["timeout"]),
            sentiment=FearGreedData(timeout=b["timeout"]),
        )
