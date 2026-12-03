"""Agent 5 - Market sentiment via the Crypto Fear & Greed index (0..100)."""
from __future__ import annotations

from ..indicators import clamp
from .base import Agent


class SentimentAgent(Agent):
    name = "sentiment"
    description = "Fear & Greed index (contrarian of momentum)"

    def analyze(self) -> tuple[float, dict]:
        values = self.hub.sentiment.fear_greed(limit=8)
        now = values[0]
        week_avg = sum(values[1:]) / max(1, len(values) - 1)
        mode = self.params.get("mode", "contrarian")

        if mode == "momentum":
            # Rising sentiment = bullish
            score = 100 * clamp((now - week_avg) / 20)
        else:
            # Contrarian: extreme fear (0) = +100, extreme greed (100) = -100
            score = 100 * clamp((50 - now) / 40)
        return score, {"fear_greed": now, "week_avg": round(week_avg, 1), "mode": mode}
