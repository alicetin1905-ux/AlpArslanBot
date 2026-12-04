"""Agent 6 - Estimated liquidation clusters (magnet effect).

Price tends to be pulled toward large pools of resting liquidations nearby,
because hitting them triggers forced market orders (stop hunts / squeezes).

  bigger / closer SHORT-liquidation clusters above  -> bullish (pull up)
  bigger / closer LONG-liquidation clusters below   -> bearish (pull down)

The cluster levels are also passed (via details) to the Trade agent, which uses
them for take-profit and stop-loss placement.
"""
from __future__ import annotations

import math

import pandas as pd

from ..indicators import clamp
from ..liquidation_map import cluster_bins, estimate_levels
from .base import Agent


class LiquidationAgent(Agent):
    name = "liquidations"
    description = "Geschatte liquidation clusters boven/onder de prijs (magneet)"

    def load_frame(self) -> pd.DataFrame:
        m = self.hub.market
        period = self.params.get("period", "5m")
        bars = int(self.params.get("bars", 500))
        kl = self.klines(period, bars, closed=False)   # the running candle's high/low matters here
        oi = m.open_interest_hist(self.symbol, period, limit=bars)
        df = pd.merge_asof(
            kl.sort_values("open_time"),
            oi[["timestamp", "sumOpenInterest"]].sort_values("timestamp"),
            left_on="open_time", right_on="timestamp", direction="nearest",
        )
        df["oi"] = df["sumOpenInterest"]
        df["taker_share"] = (df["taker_buy_base"] / df["volume"]).where(df["volume"] > 0, 0.5)
        if len(df) < 50:
            raise RuntimeError(f"te weinig data voor liquidation map ({len(df)} bars)")
        return df

    def _realized(self) -> tuple[float | None, dict]:
        """Recently REALIZED liquidations (OKX). A cascade of long liquidations is often a
        capitulation low (contrarian bullish); a short squeeze cascade often a local top."""
        src = next((ex for ex in self.hub.exchanges or [] if hasattr(ex, "liquidations")), None)
        if src is None:
            return None, {}
        window = float(self.params.get("realized_window_min", 60))
        try:
            liqs = src.liquidations(self.now_ms() - int(window * 60_000))
        except Exception as exc:
            return None, {"realized_error": str(exc)[:80]}
        longs = sum(x["btc"] for x in liqs if x["side"] == "long")
        shorts = sum(x["btc"] for x in liqs if x["side"] == "short")
        ref = float(self.params.get("cascade_btc", 150))   # BTC liquidated in the window = cascade
        score = clamp((longs - shorts) / ref)
        return score, {"realized_long_btc": round(longs, 1), "realized_short_btc": round(shorts, 1),
                       "realized_part": round(score * 100, 1)}

    def analyze(self) -> tuple[float, dict]:
        p = self.params
        df = self.load_frame()
        price = float(df["close"].iloc[-1])
        levels = estimate_levels(df, p.get("leverage_tiers"), float(p.get("maintenance_margin", 0.004)))
        max_dist = float(p.get("max_distance_pct", 6.0))
        above, below = cluster_bins(levels, price, float(p.get("bin_pct", 0.25)), max_dist)

        decay = float(p.get("decay_pct", 2.0))

        def pull(bins):
            return sum(a * math.exp(-abs(bp / price - 1) * 100 / decay) for bp, a in bins)

        pull_up, pull_down = pull(above), pull(below)
        total_pull = pull_up + pull_down
        imbalance = (pull_up - pull_down) / total_pull if total_pull > 0 else 0.0
        cluster_score = clamp(imbalance / float(p.get("imbalance_ref", 0.6)))
        realized_score, realized = self._realized()
        if realized_score is None:
            score = 100 * cluster_score
        else:
            w = float(p.get("realized_weight", 0.35))
            score = 100 * ((1 - w) * cluster_score + w * realized_score)

        def biggest(bins):
            if not bins:
                return None
            bp, a = max(bins, key=lambda x: x[1])
            return f"{bp:,.0f} ({a:,.0f} BTC, {(bp / price - 1) * 100:+.2f}%)"

        top_n = int(p.get("report_clusters", 8))
        top = lambda bins: sorted(sorted(bins, key=lambda x: -x[1])[:top_n], key=lambda x: x[0])  # noqa: E731
        return score, {
            **realized,
            "biggest_above": biggest(above),
            "biggest_below": biggest(below),
            "pull_imbalance": round(float(imbalance), 3),
            "total_above_btc": round(float(sum(a for _, a in above)), 1),
            "total_below_btc": round(float(sum(a for _, a in below)), 1),
            # used by the Trade agent for SL/TP placement: [[price, btc], ...]
            "clusters_above": [[round(float(bp), 1), round(float(a), 2)] for bp, a in top(above)],
            "clusters_below": [[round(float(bp), 1), round(float(a), 2)] for bp, a in top(below)],
        }
