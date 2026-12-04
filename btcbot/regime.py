"""Market regime detection: trending vs ranging.

Trend-following agents work best in trends, contrarian agents in ranges and at
extremes. The regime adjusts agent weights and tells the Trade agent which
contrarian agents may be ignored when they oppose a trend trade.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import pandas as pd

from .agents.base import AgentResult
from .indicators import adx, atr, ema, percentile_rank


@dataclass
class Regime:
    name: str = "neutral"          # "trend" | "range" | "neutral"
    direction: int = 0             # +1 up, -1 down (trend only)
    adx: float = 0.0
    atr_percentile: float = 0.5
    multipliers: dict = field(default_factory=dict)
    ignore_opposing: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class RegimeDetector:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or {}
        self.enabled = bool(self.cfg.get("enabled", True))

    def detect(self, df: pd.DataFrame) -> Regime:
        if not self.enabled or len(df) < 60:
            return Regime()
        period = int(self.cfg.get("adx_period", 14))
        a = float(adx(df, period).iloc[-1])
        atr_s = atr(df, period)
        atr_pct = percentile_rank(atr_s.iloc[-200:], float(atr_s.iloc[-1]))
        e50 = ema(df["close"], 50)
        direction = 1 if df["close"].iloc[-1] > e50.iloc[-1] and e50.iloc[-1] > e50.iloc[-6] else (
            -1 if df["close"].iloc[-1] < e50.iloc[-1] and e50.iloc[-1] < e50.iloc[-6] else 0)

        weights = self.cfg.get("weights", {})
        if a >= float(self.cfg.get("adx_trend", 25)) and direction != 0:
            return Regime("trend", direction, round(a, 1), round(atr_pct, 2),
                          dict(weights.get("trend", {})), list(self.cfg.get("ignore_opposing_in_trend", [])))
        if a <= float(self.cfg.get("adx_range", 20)):
            return Regime("range", 0, round(a, 1), round(atr_pct, 2), dict(weights.get("range", {})))
        return Regime("neutral", direction, round(a, 1), round(atr_pct, 2))

    @staticmethod
    def apply(results: list[AgentResult], regime: Regime) -> list[AgentResult]:
        if not regime.multipliers:
            return results
        return [replace(r, weight=round(r.weight * float(regime.multipliers.get(r.name, 1.0)), 3))
                for r in results]
