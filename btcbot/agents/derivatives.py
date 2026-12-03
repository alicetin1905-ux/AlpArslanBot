"""Agent 2 - Derivatives positioning: funding rate + long/short ratios.

Logic (mostly contrarian):
  * High positive funding  -> longs are crowded/paying  -> bearish
  * Negative funding       -> shorts are crowded         -> bullish
  * Retail (all accounts) heavily long                  -> bearish
  * Top traders more long than retail ("smart money")   -> bullish
"""
from __future__ import annotations

import math

from ..indicators import clamp
from .base import Agent


class DerivativesAgent(Agent):
    name = "derivatives"
    description = "Funding rate, global L/S ratio, top-trader vs retail"

    def analyze(self) -> tuple[float, dict]:
        m = self.hub.market
        period = self.params.get("period", "1h")
        neutral = float(self.params.get("funding_neutral", 0.0001))
        extreme = float(self.params.get("funding_extreme", 0.0004))

        funding = m.premium_index(self.symbol)["funding_rate"]
        hist = m.funding_history(self.symbol, limit=6)
        avg_funding = (sum(hist) + funding) / (len(hist) + 1)
        funding_score = -clamp((avg_funding - neutral) / extreme)

        global_ls = m.global_long_short_ratio(self.symbol, period, limit=5)["longShortRatio"].iloc[-1]
        top_ls = m.top_trader_position_ratio(self.symbol, period, limit=5)["longShortRatio"].iloc[-1]

        # ln(2.5) => ratio of 2.5 (71% of accounts long) counts as extreme
        retail_score = -clamp(math.log(global_ls) / math.log(2.5))
        smart_score = clamp((top_ls - global_ls) / 0.5)

        score = 100 * (0.5 * funding_score + 0.25 * retail_score + 0.25 * smart_score)
        return score, {
            "funding_rate": round(funding, 6),
            "avg_funding": round(avg_funding, 6),
            "global_ls_ratio": round(global_ls, 3),
            "top_trader_ls_ratio": round(top_ls, 3),
            "funding_part": round(50 * funding_score, 1),
            "retail_part": round(25 * retail_score, 1),
            "smart_money_part": round(25 * smart_score, 1),
        }
