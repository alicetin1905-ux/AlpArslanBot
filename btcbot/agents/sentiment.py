"""Agent 5 - Market sentiment: Fear & Greed index + crypto news.

  * Fear & Greed (0..100): contrarian by default - extreme fear = bullish.
  * News: bullish headlines = bullish, bearish headlines = bearish (momentum).

Both parts are combined with their own weights. If one source fails the other
is used alone; the agent only fails when both are unavailable.
"""
from __future__ import annotations

from ..indicators import clamp
from ..news_scoring import score_news
from .base import Agent


class SentimentAgent(Agent):
    name = "sentiment"
    description = "Fear & Greed index + bullish/bearish crypto nieuws"

    def _fear_greed(self) -> tuple[float, dict]:
        values = self.hub.sentiment.fear_greed(limit=8)
        now = values[0]
        week_avg = sum(values[1:]) / max(1, len(values) - 1)
        mode = self.params.get("mode", "contrarian")
        if mode == "momentum":
            score = 100 * clamp((now - week_avg) / 20)      # rising sentiment = bullish
        elif self.params.get("fng_extremes_only", True):
            # F&G changes once a day: use it as a filter that only speaks at extremes
            fear, greed = float(self.params.get("extreme_fear", 25)), float(self.params.get("extreme_greed", 75))
            if now <= fear:
                score = 100 * clamp((fear - now) / fear * 0.6 + 0.4)       # 25 -> +40, 0 -> +100
            elif now >= greed:
                score = -100 * clamp((now - greed) / (100 - greed) * 0.6 + 0.4)
            else:
                score = 0.0
        else:
            score = 100 * clamp((50 - now) / 40)            # extreme fear = +100
        return score, {"fear_greed": now, "fng_week_avg": round(week_avg, 1), "fng_mode": mode}

    def _news(self) -> tuple[float, dict]:
        p = self.params.get("news", {})
        items = self.hub.news.headlines()
        avg, scored = score_news(items, self.now_ms(), classifier=self.hub.news_classifier,
                                 lookback_hours=float(p.get("lookback_hours", 24)),
                                 half_life_hours=float(p.get("half_life_hours", 6)))
        min_articles = int(p.get("min_articles", 5))
        if len(scored) < min_articles:
            raise RuntimeError(f"te weinig relevante artikelen ({len(scored)}/{min_articles})")
        score = 100 * clamp(avg / float(p.get("score_ref", 0.35)))
        top = sorted(scored, key=lambda n: n.score * n.weight)
        fmt = lambda n: f"{n.score:+.2f} {n.item.title[:100]}"  # noqa: E731
        return score, {
            "news_avg": round(avg, 3),
            "news_articles": len(scored),
            "news_bullish": sum(1 for n in scored if n.score >= 0.3),
            "news_bearish": sum(1 for n in scored if n.score <= -0.3),
            "news_method": "ai" if any(n.method == "ai" for n in scored) else "woordenlijst",
            "top_bearish": [fmt(n) for n in top[:3] if n.score < 0],
            "top_bullish": [fmt(n) for n in reversed(top[-3:]) if n.score > 0],
        }

    def analyze(self) -> tuple[float, dict]:
        news_cfg = self.params.get("news", {})
        parts: list[tuple[str, float, float, dict]] = []   # (name, weight, score, details)
        errors = {}

        try:
            s, d = self._fear_greed()
            parts.append(("fng", float(self.params.get("fear_greed_weight", 0.5)), s, d))
        except Exception as exc:
            errors["fng_error"] = f"{type(exc).__name__}: {exc}"

        if news_cfg.get("enabled", True) and getattr(self.hub, "news", None) is not None:
            try:
                s, d = self._news()
                parts.append(("news", float(news_cfg.get("weight", 0.5)), s, d))
            except Exception as exc:
                errors["news_error"] = f"{type(exc).__name__}: {exc}"

        if not parts:
            raise RuntimeError("; ".join(errors.values()) or "geen sentiment-bron beschikbaar")

        total_w = sum(w for _, w, _, _ in parts)
        score = sum(w * s for _, w, s, _ in parts) / total_w
        details: dict = {f"{name}_score": round(s, 1) for name, _, s, _ in parts}
        merged = {k: v for _, _, _, d in parts for k, v in d.items()}
        for key in ("fear_greed", "news_articles"):   # most useful first (console shows 4)
            if key in merged:
                details[key] = merged.pop(key)
        details.update(merged)
        details.update(errors)
        return score, details
