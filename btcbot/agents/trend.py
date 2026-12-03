"""Agent 1 - Trend / price action on multiple timeframes."""
from __future__ import annotations

from ..indicators import clamp, ema, macd
from .base import Agent


class TrendAgent(Agent):
    name = "trend"
    description = "EMA 20/50/200, MACD en EMA-helling op meerdere timeframes"

    def _score_timeframe(self, interval: str) -> tuple[float, dict]:
        df = self.hub.market.klines(self.symbol, interval, limit=300)
        close = df["close"]
        e20, e50, e200 = ema(close, 20), ema(close, 50), ema(close, 200)
        _, _, hist = macd(close)
        price = close.iloc[-1]

        parts = {
            # Price above/below the long-term trend
            "price_vs_ema200": 25 if price > e200.iloc[-1] else -25,
            # Short-term trend vs medium-term trend
            "ema20_vs_ema50": 25 if e20.iloc[-1] > e50.iloc[-1] else -25,
            # Momentum: MACD histogram
            "macd_hist": 25 * clamp(hist.iloc[-1] / (price * 0.001)),
            # Slope of EMA50 over the last 5 candles (0.5% = full points)
            "ema50_slope": 25 * clamp((e50.iloc[-1] / e50.iloc[-6] - 1) / 0.005),
        }
        return sum(parts.values()), {k: round(v, 1) for k, v in parts.items()}

    def analyze(self) -> tuple[float, dict]:
        timeframes: dict = self.params.get("timeframes", {"1h": 0.5, "4h": 0.5})
        total_w = sum(timeframes.values())
        score, details = 0.0, {}
        for interval, w in timeframes.items():
            tf_score, parts = self._score_timeframe(interval)
            score += tf_score * w / total_w
            details[interval] = {"score": round(tf_score, 1), **parts}
        return score, details
