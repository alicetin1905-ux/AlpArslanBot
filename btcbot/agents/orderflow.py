"""Agent 4 - Order flow: taker buy/sell delta (CVD) + order book imbalance."""
from __future__ import annotations

from ..indicators import clamp
from .base import Agent


class OrderFlowAgent(Agent):
    name = "orderflow"
    description = "Cumulative volume delta (taker kopers vs verkopers) + orderboek"

    def analyze(self) -> tuple[float, dict]:
        m = self.hub.market
        interval = self.params.get("interval", "5m")
        lookback = int(self.params.get("lookback", 24))
        cvd_ref = float(self.params.get("cvd_ref", 0.12))
        band = float(self.params.get("book_band_pct", 0.5)) / 100
        book_ref = float(self.params.get("book_ref", 0.30))

        # --- CVD from klines: taker buy volume vs total volume
        kl = m.klines(self.symbol, interval, limit=lookback).tail(lookback)
        buy = kl["taker_buy_base"].sum()
        total = kl["volume"].sum()
        delta_ratio = (2 * buy - total) / total if total > 0 else 0.0   # -1..1
        # recent half vs full window: is buying pressure accelerating?
        recent = kl.tail(max(1, lookback // 4))
        r_total = recent["volume"].sum()
        recent_ratio = (2 * recent["taker_buy_base"].sum() - r_total) / r_total if r_total > 0 else 0.0
        flow_score = clamp((0.7 * delta_ratio + 0.3 * recent_ratio) / cvd_ref)

        # --- Order book imbalance within +/- band around mid price
        book = m.depth(self.symbol, limit=500)
        mid = (book["bids"][0][0] + book["asks"][0][0]) / 2
        bid_vol = sum(q for p, q in book["bids"] if p >= mid * (1 - band))
        ask_vol = sum(q for p, q in book["asks"] if p <= mid * (1 + band))
        imbalance = (bid_vol - ask_vol) / (bid_vol + ask_vol) if bid_vol + ask_vol > 0 else 0.0
        book_score = clamp(imbalance / book_ref)

        score = 100 * (0.65 * flow_score + 0.35 * book_score)
        return score, {
            "delta_ratio": round(delta_ratio, 4),
            "recent_delta_ratio": round(recent_ratio, 4),
            "book_imbalance": round(imbalance, 4),
            "bid_volume_btc": round(bid_vol, 2),
            "ask_volume_btc": round(ask_vol, 2),
            "flow_part": round(65 * flow_score, 1),
            "book_part": round(35 * book_score, 1),
        }
