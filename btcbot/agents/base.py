"""Base class shared by the 5 data agents.

Every agent:
  1. collects its own data,
  2. turns it into a score between -100 (very bearish) and +100 (very bullish),
  3. converts that score to a signal: +1 / 0 / -1 using its threshold.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

from ..data.hub import DataHub

log = logging.getLogger(__name__)


@dataclass
class AgentResult:
    name: str
    score: float           # -100 .. +100
    signal: int            # -1, 0, +1
    weight: float = 1.0
    ok: bool = True        # False when data could not be collected
    details: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    threshold: float = 30.0
    raw_score: float | None = None   # score before smoothing (SignalFilter)

    def to_dict(self) -> dict:
        return asdict(self)


def score_to_signal(score: float, threshold: float) -> int:
    if score >= threshold:
        return 1
    if score <= -threshold:
        return -1
    return 0


class Agent(ABC):
    name: str = "agent"
    description: str = ""

    def __init__(self, hub: DataHub, symbol: str, params: dict | None = None):
        self.hub = hub
        self.symbol = symbol
        self.params = params or {}
        self.threshold = float(self.params.get("threshold", 30))
        self.weight = float(self.params.get("weight", 1.0))

    @abstractmethod
    def analyze(self) -> tuple[float, dict]:
        """Return (score in -100..100, details)."""

    def now_ms(self) -> int:
        return self.hub.now_ms()

    def klines(self, interval: str, limit: int, closed: bool = True):
        """Futures candles; by default only CLOSED candles (the running candle is noise)."""
        df = self.hub.market.klines(self.symbol, interval, limit=limit + (1 if closed else 0))
        if closed:
            df = df[df["close_time"] < self.now_ms()]
        return df.tail(limit).reset_index(drop=True)

    def run(self) -> AgentResult:
        try:
            score, details = self.analyze()
            score = round(max(-100.0, min(100.0, float(score))), 2)
            return AgentResult(self.name, score, score_to_signal(score, self.threshold),
                               self.weight, True, details, threshold=self.threshold, raw_score=score)
        except Exception as exc:  # data errors must never crash the bot
            log.warning("Agent %s failed: %s", self.name, exc)
            return AgentResult(self.name, 0.0, 0, self.weight, False, {}, f"{type(exc).__name__}: {exc}",
                               threshold=self.threshold)
