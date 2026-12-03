"""Estimated liquidation clusters ("liquidation heatmap") from public Binance data.

Binance does not publish where open positions will be liquidated, so we estimate it,
in the same spirit as commercial heatmaps (but with our own simple model):

  1. For every bar where open interest (OI) rises, new positions were opened at
     roughly that bar's typical price. Every contract has a long and a short side;
     the aggressive (taker) side tends to be the leveraged one, so the new OI is
     split over longs/shorts using that bar's taker-buy share.
  2. Each new position is spread over leverage tiers (10x, 25x, 50x, 100x) and gets a
     liquidation price:   long  = entry * (1 - 1/L + mmr)
                          short = entry * (1 + 1/L - mmr)
  3. When price later trades through a level, those positions are gone (liquidated).
  4. When OI falls, positions were closed: all tracked positions shrink proportionally.

What remains are the estimated resting liquidations: short liquidations above the
price, long liquidations below it. Large nearby clusters act as "magnets".
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

DEFAULT_TIERS = {10: 0.30, 25: 0.30, 50: 0.25, 100: 0.15}


@dataclass
class LiqLevel:
    price: float
    side: str        # "long" = long positions liquidated here (below price), "short" = above
    amount: float    # BTC


def estimate_levels(df: pd.DataFrame, tiers: dict | None = None, mmr: float = 0.004) -> list[LiqLevel]:
    """df columns: high, low, close, oi (BTC), taker_share (0..1), oldest first."""
    tiers = {float(k): float(v) for k, v in (tiers or DEFAULT_TIERS).items()}
    total_w = sum(tiers.values())
    levels: list[LiqLevel] = []
    high, low, close = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    oi, share = df["oi"].to_numpy(), df["taker_share"].to_numpy()

    for i in range(1, len(df)):
        # 1. levels traded through in this bar are liquidated
        levels = [lv for lv in levels
                  if not ((lv.side == "long" and low[i] <= lv.price) or
                          (lv.side == "short" and high[i] >= lv.price))]
        # 2. OI change
        d_oi = oi[i] - oi[i - 1]
        if d_oi < 0 and oi[i - 1] > 0:
            keep = max(0.0, 1 + d_oi / oi[i - 1])
            for lv in levels:
                lv.amount *= keep
        elif d_oi > 0:
            entry = (high[i] + low[i] + close[i]) / 3
            s = min(max(float(share[i]), 0.0), 1.0)
            for lev, w in tiers.items():
                frac = w / total_w
                levels.append(LiqLevel(entry * (1 - 1 / lev + mmr), "long", 2 * d_oi * s * frac))
                levels.append(LiqLevel(entry * (1 + 1 / lev - mmr), "short", 2 * d_oi * (1 - s) * frac))
    return [lv for lv in levels if lv.amount > 0]


def cluster_bins(levels: list[LiqLevel], price: float, bin_pct: float = 0.25,
                 max_distance_pct: float = 6.0) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Group levels into price bins. Returns (above, below) as [(bin_price, btc)], nearest first."""
    width = price * bin_pct / 100
    above: dict[int, float] = {}
    below: dict[int, float] = {}
    for lv in levels:
        if abs(lv.price / price - 1) * 100 > max_distance_pct:
            continue
        key = round(lv.price / width)
        if lv.side == "short" and lv.price > price:
            above[key] = above.get(key, 0.0) + lv.amount
        elif lv.side == "long" and lv.price < price:
            below[key] = below.get(key, 0.0) + lv.amount
    up = sorted(((k * width, a) for k, a in above.items()), key=lambda x: x[0])
    down = sorted(((k * width, a) for k, a in below.items()), key=lambda x: -x[0])
    return up, down
