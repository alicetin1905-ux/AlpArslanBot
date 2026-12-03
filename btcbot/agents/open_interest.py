"""Agent 3 - Open interest vs price.

  price up   + OI up    -> new longs enter, strong bullish trend
  price down + OI up    -> new shorts enter, strong bearish trend
  price up   + OI down  -> short covering, weak bullish
  price down + OI down  -> long liquidation, weak bearish
"""
from __future__ import annotations

from ..indicators import clamp
from .base import Agent


class OpenInterestAgent(Agent):
    name = "open_interest"
    description = "Verandering open interest t.o.v. prijsverandering"

    def analyze(self) -> tuple[float, dict]:
        m = self.hub.market
        period = self.params.get("period", "1h")
        lookback = int(self.params.get("lookback", 12))
        price_ref = float(self.params.get("price_ref_pct", 2.0))
        oi_ref = float(self.params.get("oi_ref_pct", 3.0))

        oi = m.open_interest_hist(self.symbol, period, limit=lookback + 1)["sumOpenInterest"]
        kl = m.klines(self.symbol, period, limit=lookback + 1)["close"]

        oi_chg = (oi.iloc[-1] / oi.iloc[0] - 1) * 100
        price_chg = (kl.iloc[-1] / kl.iloc[0] - 1) * 100

        price_strength = clamp(price_chg / price_ref)   # -1..1, direction
        oi_strength = clamp(oi_chg / oi_ref)            # -1..1
        conviction = 0.5 + 0.5 * oi_strength            # 0..1: rising OI = conviction

        score = 100 * price_strength * conviction
        if price_chg >= 0:
            regime = "nieuwe longs" if oi_chg >= 0 else "short covering"
        else:
            regime = "nieuwe shorts" if oi_chg >= 0 else "long liquidaties"
        return score, {
            "oi_change_pct": round(oi_chg, 2),
            "price_change_pct": round(price_chg, 2),
            "conviction": round(conviction, 2),
            "regime": regime,
        }
