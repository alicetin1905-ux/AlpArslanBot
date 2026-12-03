"""Agent 3 - Open interest vs price.

  price up   + OI up    -> new longs, strong bullish trend
  price down + OI up    -> new shorts, strong bearish trend
  price up/down + OI down -> covering / liquidation, weak move

Changes are measured relative to the typical size of such changes recently
(adapts to the volatility of the market), and OI is combined over Binance + OKX/Bybit when available.

Flush: a sharp OI drop together with a big price move is a forced unwind
(capitulation after a dump / exhaustion after a squeeze) -> contrarian signal.
"""
from __future__ import annotations

import pandas as pd

from ..indicators import clamp, vol_norm
from .base import Agent


def _pct_changes(series: pd.Series, n: int) -> pd.Series:
    return (series / series.shift(n) - 1).dropna() * 100


class OpenInterestAgent(Agent):
    name = "open_interest"
    description = "OI-verandering vs prijs (genormaliseerd, meerdere beurzen) + flush-detectie"

    def analyze(self) -> tuple[float, dict]:
        m = self.hub.market
        period = self.params.get("period", "1h")
        n = int(self.params.get("lookback", 12))
        hist_len = int(self.params.get("history", 500))

        oi = m.open_interest_hist(self.symbol, period, limit=hist_len)["sumOpenInterest"].reset_index(drop=True)
        kl = self.klines(period, hist_len)["close"].reset_index(drop=True)

        oi_changes = _pct_changes(oi, n)
        px_changes = _pct_changes(kl, n)
        oi_chg_binance = float(oi_changes.iloc[-1])
        price_chg = float(px_changes.iloc[-1])

        # combine OI change over exchanges, weighted by OI size
        sizes = {"binance": (float(oi.iloc[-1]), oi_chg_binance)}
        for ex in self.hub.exchanges or []:
            try:
                h = ex.open_interest_hist(period, limit=n + 1)["oi"]
                if len(h) > n:
                    sizes[ex.name] = (float(h.iloc[-1]), (h.iloc[-1] / h.iloc[-1 - n] - 1) * 100)
            except Exception:
                continue
        total = sum(s for s, _ in sizes.values())
        oi_chg = sum(s * c for s, c in sizes.values()) / total

        # size relative to typical moves (keeps the direction of a persistent trend)
        oi_z = vol_norm(oi_changes.iloc[:-1], oi_chg)
        px_z = vol_norm(px_changes.iloc[:-1], price_chg)
        if oi_z is None or px_z is None:   # not enough history: fixed references
            oi_z = oi_chg / float(self.params.get("oi_ref_pct", 3.0)) * 2
            px_z = price_chg / float(self.params.get("price_ref_pct", 2.0)) * 2

        price_strength = clamp(px_z / 2.0)
        conviction = 0.5 + 0.5 * clamp(oi_z / 2.0)
        score = 100 * price_strength * conviction

        flush_z = float(self.params.get("flush_z", 2.0))
        flush = None
        if oi_z <= -flush_z and abs(px_z) >= 1.5:
            # forced unwind: after a dump -> bullish, after a pump -> bearish
            flush = "capitulatie (longs geflusht)" if px_z < 0 else "squeeze-uitputting (shorts geflusht)"
            score = -100 * clamp(px_z / 2.0) * clamp(abs(oi_z) / 3.0, 0, 1) * float(
                self.params.get("flush_strength", 0.7))

        if flush:
            regime = flush
        elif price_chg >= 0:
            regime = "nieuwe longs" if oi_chg >= 0 else "short covering"
        else:
            regime = "nieuwe shorts" if oi_chg >= 0 else "long liquidaties"
        return score, {
            "oi_change_pct": round(oi_chg, 2),
            "price_change_pct": round(price_chg, 2),
            "oi_z": round(oi_z, 2),
            "price_z": round(px_z, 2),
            "regime": regime,
            "exchanges": sorted(sizes),
        }
