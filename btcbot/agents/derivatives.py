"""Agent 2 - Derivatives positioning (mostly contrarian).

  * Funding (Binance + OKX/Bybit when available): high vs its own 30-day history
    AND high in absolute terms -> longs crowded -> bearish.
  * Premium index (perp vs spot, real-time): unusually high premium -> bearish.
  * Retail (all accounts) heavily long -> bearish.
  * Top traders more long than retail ("smart money") -> bullish.
"""
from __future__ import annotations

import math

from ..indicators import clamp, zscore
from .base import Agent


class DerivativesAgent(Agent):
    name = "derivatives"
    description = "Funding (z-score, multi-exchange), premium, global L/S, top-trader vs retail"

    def _funding(self) -> tuple[float, dict]:
        m = self.hub.market
        neutral = float(self.params.get("funding_neutral", 0.0001))
        extreme = float(self.params.get("funding_extreme", 0.0004))
        current = m.premium_index(self.symbol)["funding_rate"]
        hist = m.funding_history(self.symbol, limit=int(self.params.get("funding_history", 90)))
        rates = {"binance": current}
        for ex in self.hub.exchanges or []:
            try:
                rates[ex.name] = ex.funding_rate()
            except Exception:  # other exchanges are a bonus, never a requirement
                continue
        avg_now = sum(rates.values()) / len(rates)
        recent = (sum(hist[-3:]) + avg_now) / (len(hist[-3:]) + 1) if hist else avg_now
        z = zscore(hist, recent)
        absolute = clamp((recent - neutral) / extreme)
        part = -(0.5 * clamp(z / 2.5) + 0.5 * absolute) if z is not None else -absolute
        return part, {"funding_rates": {k: round(v, 6) for k, v in rates.items()},
                      "funding_recent": round(recent, 6), "funding_z": None if z is None else round(z, 2)}

    def _premium(self) -> tuple[float | None, dict]:
        try:
            pk = self.hub.market.premium_klines(self.symbol, "1h", limit=168)
        except Exception as exc:
            return None, {"premium_error": str(exc)[:80]}
        pk = pk[pk["close_time"] < self.now_ms()]
        if len(pk) < 24:
            return None, {}
        current = float(pk["close"].iloc[-1])
        z = zscore(pk["close"].iloc[:-1], current) or 0.0
        return -clamp(z / 2.5), {"premium": round(current, 6), "premium_z": round(z, 2)}

    def analyze(self) -> tuple[float, dict]:
        m = self.hub.market
        period = self.params.get("period", "1h")

        funding_part, details = self._funding()
        premium_part, pd_ = self._premium()
        details.update(pd_)

        global_ls = m.global_long_short_ratio(self.symbol, period, limit=5)["longShortRatio"].iloc[-1]
        top_ls = m.top_trader_position_ratio(self.symbol, period, limit=5)["longShortRatio"].iloc[-1]
        retail_part = -clamp(math.log(global_ls) / math.log(2.5))   # 2.5 = 71% long = extreme
        smart_part = clamp((top_ls - global_ls) / 0.5)

        parts = {"funding": (0.35, funding_part), "retail": (0.2, retail_part), "smart_money": (0.25, smart_part)}
        if premium_part is not None:
            parts["premium"] = (0.2, premium_part)
        total_w = sum(w for w, _ in parts.values())
        score = 100 * sum(w * v for w, v in parts.values()) / total_w
        details.update({
            "global_ls_ratio": round(global_ls, 3),
            "top_trader_ls_ratio": round(top_ls, 3),
            **{f"{k}_part": round(100 * w * v / total_w, 1) for k, (w, v) in parts.items()},
        })
        return score, details
