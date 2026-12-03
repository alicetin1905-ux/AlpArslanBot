"""Agent 7 - Coinbase premium: US (institutional) spot demand.

Premium = Coinbase BTC-USD price / Binance BTC-USDT price - 1.
  * Coinbase trading ABOVE its usual spread vs Binance -> US buyers are pushing -> bullish
  * Coinbase at a discount                           -> US selling          -> bearish
The level is compared with its own history (the USD/USDT basis drifts), and a
rising premium adds to the signal.
"""
from __future__ import annotations

import pandas as pd

from ..indicators import clamp, zscore
from .base import Agent


class CoinbasePremiumAgent(Agent):
    name = "coinbase_premium"
    description = "Coinbase BTC-USD vs Binance BTC-USDT premium (Amerikaanse vraag)"

    def analyze(self) -> tuple[float, dict]:
        if self.hub.coinbase is None:
            raise RuntimeError("Coinbase-bron niet geconfigureerd")
        interval = self.params.get("interval", "15m")
        trend_bars = int(self.params.get("trend_bars", 4))

        cb = self.hub.coinbase.candles(interval)
        if self.hub.spot is not None:
            bn = self.hub.spot.klines(interval, limit=len(cb) + 5)
        else:
            bn = self.hub.market.klines(self.symbol, interval, limit=len(cb) + 5)
        now = self.now_ms()
        df = pd.merge(cb[["open_time", "close"]], bn[["open_time", "close", "close_time"]],
                      on="open_time", suffixes=("_cb", "_bn"))
        df = df[df["close_time"] < now]      # closed candles only
        if len(df) < 50:
            raise RuntimeError(f"te weinig overlappende candles ({len(df)})")

        prem = (df["close_cb"] / df["close_bn"] - 1) * 100          # in %
        current = float(prem.iloc[-trend_bars:].mean())
        level_z = zscore(prem.iloc[:-trend_bars], current) or 0.0
        prev = float(prem.iloc[-3 * trend_bars:-trend_bars].mean())
        trend_z = zscore(prem.diff(trend_bars).dropna().iloc[:-1], current - prev) or 0.0

        score = 100 * (0.65 * clamp(level_z / 2.0) + 0.35 * clamp(trend_z / 2.0))
        return score, {
            "premium_pct": round(current, 4),
            "premium_avg_pct": round(float(prem.mean()), 4),
            "level_z": round(level_z, 2),
            "trend_z": round(trend_z, 2),
        }
