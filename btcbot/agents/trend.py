"""Agent 1 - Trend / price action on multiple timeframes.

All components are measured in ATR units, so "how far above the EMA" means the
same in a quiet and in a volatile market (no binary +/- jumps around an EMA).
ADX scales the result: a weak trend (low ADX) counts less.
"""
from __future__ import annotations

from ..indicators import adx, atr, clamp, ema, macd
from .base import Agent


class TrendAgent(Agent):
    name = "trend"
    description = "Afstand tot EMA 20/50/200 in ATR, MACD, EMA-helling, ADX op meerdere timeframes"

    def _score_timeframe(self, interval: str) -> tuple[float, dict]:
        df = self.klines(interval, 300)
        close = df["close"]
        a = float(atr(df, 14).iloc[-1]) or 1e-9
        e20, e50, e200 = ema(close, 20), ema(close, 50), ema(close, 200)
        _, _, hist = macd(close)
        price = close.iloc[-1]
        adx_v = float(adx(df, 14).iloc[-1])

        parts = {
            "dist_ema50": 30 * clamp((price - e50.iloc[-1]) / a / 2.0),      # 2 ATR above = max
            "ema20_vs_50": 20 * clamp((e20.iloc[-1] - e50.iloc[-1]) / a / 1.0),
            "dist_ema200": 20 * clamp((price - e200.iloc[-1]) / a / 4.0),
            "macd_hist": 15 * clamp(hist.iloc[-1] / a / 0.5),
            "ema50_slope": 15 * clamp((e50.iloc[-1] - e50.iloc[-6]) / a / 1.0),
        }
        raw = sum(parts.values())
        lo, hi = float(self.params.get("adx_weak", 15)), float(self.params.get("adx_strong", 30))
        strength = 0.6 + 0.4 * clamp((adx_v - lo) / max(hi - lo, 1e-9), 0, 1)
        return raw * strength, {"score": round(raw * strength, 1), "adx": round(adx_v, 1),
                                **{k: round(v, 1) for k, v in parts.items()}}

    def analyze(self) -> tuple[float, dict]:
        timeframes: dict = self.params.get("timeframes", {"1h": 0.5, "4h": 0.5})
        total_w = sum(timeframes.values())
        score, details = 0.0, {}
        for interval, w in timeframes.items():
            tf_score, parts = self._score_timeframe(interval)
            score += tf_score * w / total_w
            details[interval] = parts
        return score, details
