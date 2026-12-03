"""Agent 4 - Order flow.

  * Perp CVD: net aggressive buying (taker buy vs sell) relative to its typical size.
  * Spot CVD (Binance spot): moves led by spot buying tend to last longer than
    perp-only (leveraged) moves, so spot flow gets its own say.
  * CVD divergence: price makes a higher high but buying pressure does not -> bearish
    (and vice versa).
  * Order book imbalance: easy to spoof, so it is averaged over several cycles
    and gets a low weight.
"""
from __future__ import annotations

from collections import deque

import pandas as pd

from ..indicators import clamp, vol_norm
from .base import Agent


def _delta_ratio(df: pd.DataFrame) -> pd.Series:
    """Per-candle net taker flow in -1..1."""
    vol = df["volume"].where(df["volume"] > 0)
    return ((2 * df["taker_buy_base"] - df["volume"]) / vol).fillna(0.0)


def _flow_z(df: pd.DataFrame, n: int) -> tuple[float, float]:
    """(last n-candle volume-weighted delta in units of its typical size, raw ratio)."""
    delta = 2 * df["taker_buy_base"] - df["volume"]
    window_ratio = (delta.rolling(n).sum() / df["volume"].rolling(n).sum()).dropna()
    current = float(window_ratio.iloc[-1])
    z = vol_norm(window_ratio.iloc[:-n], current)
    return (z if z is not None else current / 0.06), current


class OrderFlowAgent(Agent):
    name = "orderflow"
    description = "Perp + spot CVD (z-score), CVD-divergentie, gemiddeld orderboek"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._book_history: deque = deque(maxlen=int(self.params.get("book_snapshots", 5)))

    def _divergence(self, df: pd.DataFrame) -> float:
        """+1 bullish divergence, -1 bearish, 0 none (compare 2nd half vs 1st half of window)."""
        half = len(df) // 2
        a, b = df.iloc[:half], df.iloc[half:]
        cvd = (2 * df["taker_buy_base"] - df["volume"]).cumsum()
        cvd_a, cvd_b = cvd.iloc[:half], cvd.iloc[half:]
        if b["high"].max() > a["high"].max() and cvd_b.max() < cvd_a.max():
            return -1.0
        if b["low"].min() < a["low"].min() and cvd_b.min() > cvd_a.min():
            return 1.0
        return 0.0

    def _book(self) -> float | None:
        band = float(self.params.get("book_band_pct", 0.5)) / 100
        try:
            book = self.hub.market.depth(self.symbol, limit=500)
        except Exception:
            return None
        mid = (book["bids"][0][0] + book["asks"][0][0]) / 2
        bid_vol = sum(q for p, q in book["bids"] if p >= mid * (1 - band))
        ask_vol = sum(q for p, q in book["asks"] if p <= mid * (1 + band))
        if bid_vol + ask_vol <= 0:
            return None
        self._book_history.append((bid_vol - ask_vol) / (bid_vol + ask_vol))
        return sum(self._book_history) / len(self._book_history)

    def analyze(self) -> tuple[float, dict]:
        interval = self.params.get("interval", "5m")
        n = int(self.params.get("lookback", 24))
        history = int(self.params.get("history", 600))

        perp = self.klines(interval, history)
        perp_z, perp_ratio = _flow_z(perp, n)
        details = {"perp_delta": round(perp_ratio, 4), "perp_z": round(perp_z, 2)}

        flow = clamp(perp_z / 2.0)
        spot_z = None
        if self.hub.spot is not None:
            try:
                spot = self.hub.spot.klines(interval, limit=history + 1)
                spot = spot[spot["close_time"] < self.now_ms()].tail(history)
                spot_z, spot_ratio = _flow_z(spot, n)
                details.update({"spot_delta": round(spot_ratio, 4), "spot_z": round(spot_z, 2)})
                # spot-led: both agree -> full; perp-only -> spot pulls it toward neutral
                flow = 0.5 * clamp(perp_z / 2.0) + 0.5 * clamp(spot_z / 2.0)
                details["led_by"] = "spot" if abs(spot_z) > abs(perp_z) else "perp"
            except Exception as exc:
                details["spot_error"] = str(exc)[:80]

        divergence = self._divergence(perp.tail(n * 2))
        book = self._book()
        parts = {"flow": (0.6, flow), "divergence": (0.25, divergence)}
        if book is not None:
            parts["book"] = (0.15, clamp(book / float(self.params.get("book_ref", 0.30))))
            details["book_imbalance_avg"] = round(book, 4)
        total_w = sum(w for w, _ in parts.values())
        score = 100 * sum(w * v for w, v in parts.values()) / total_w
        details.update({f"{k}_part": round(100 * w * v / total_w, 1) for k, (w, v) in parts.items()})
        return score, details
