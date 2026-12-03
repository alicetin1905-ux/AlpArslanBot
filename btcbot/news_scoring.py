"""Rule-based bullish/bearish scoring of (English) crypto headlines.

Each headline gets a score in -1..+1 from a weighted word list, with simple
negation handling ("no need to panic", "not a crash"). Only Bitcoin / crypto
related news counts; the aggregate is time-decayed so fresh news weighs more.

Word lists are deliberately easy to extend: add a (regex, weight) tuple below.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .data.news import NewsItem

# (regex, weight) - weights roughly: 1.0 = strongly price-moving, 0.3 = mild
BULLISH: list[tuple[str, float]] = [
    (r"surg(e|es|ed|ing)|soar(s|ed|ing)?|skyrocket\w*|moon(s|ing)?", 1.0),
    (r"rall(y|ies|ied|ying)|rebound(s|ed)?|recover(s|ed|y|ing)?|bounce(s|d)?", 0.8),
    (r"jump(s|ed)?|climb(s|ed)?|gain(s|ed)?|rise(s)?|rising|ris(es|en)|up \d+%|pump(s|ed)?", 0.6),
    (r"all[- ]time high|record high|new high|\bath\b|breakout|breaks? (above|out)", 1.0),
    (r"bullish|optimis\w*|upside", 0.8),
    (r"inflows?", 0.8),
    (r"(buys|bought|buying|purchas\w*|accumulat\w*|adds?) (\$?[\d.,]+ ?(million|billion|m|b) (of |in |worth of )?)?(bitcoin|btc)", 0.8),
    (r"etf (approv\w*|launch\w*)|approv\w* .{0,30}etf", 1.0),
    (r"adopt(s|ion|ed)|legal tender|strategic (bitcoin )?reserve", 0.8),
    (r"short (squeeze|covering)", 0.7),
    (r"rate cuts?|cuts? (interest )?rates|dovish|easing|stimulus", 0.7),
    (r"partnership|integrat(es|ion)|institutional (demand|adoption|interest)", 0.4),
    (r"clarity|green light|wins? (case|lawsuit)|dismiss(es|ed)? .{0,30}(case|lawsuit|charges)", 0.6),
]

BEARISH: list[tuple[str, float]] = [
    (r"crash(es|ed|ing)?|plung(e|es|ed|ing)|collaps(e|es|ed|ing)|capitulat\w*|bloodbath", 1.0),
    (r"tumbl(e|es|ed|ing)|slump(s|ed)?|sink(s|ing)?|sank|sell-?off|dump(s|ed|ing)?", 0.8),
    (r"slid(e|es)?|slips?|slipped|drop(s|ped)?|fall(s|ing)?|fell|declin(e|es|ed)|down \d+%|lows?\b", 0.6),
    (r"bearish|pessimis\w*|downside", 0.8),
    (r"outflows?", 0.8),
    (r"hack(s|ed|er|ers)?|exploit(s|ed)?|stolen|drain(ed|s)?|breach", 1.0),
    (r"bankrupt\w*|insolven\w*|liquidat(ion|ions|ed)|margin call", 0.8),
    (r"\bbans?\b|banned|crackdown|lawsuit|sues|sued|charged|fraud|probe|investigat\w*|subpoena", 0.7),
    (r"reject(s|ed|ion)?|delay(s|ed)?|postpon\w*|denied|denies", 0.6),
    (r"rate hikes?|hikes? (interest )?rates|hawkish|recession|tariffs?", 0.7),
    (r"fears?|panic\w*|warn(s|ing|ings)?|threat(s|en|ens)?|risk(s|y)?\b|concerns?|uncertain\w*", 0.4),
    (r"sell(s|ing)? (its |their )?(bitcoin|btc)|unload\w*|offload\w*", 0.7),
]

NEGATIONS = re.compile(r"\b(no|not|never|without|haven't|hasn't|isn't|aren't|won't|don't|doesn't|"
                       r"didn't|despite|fails? to|unlikely|ahead of the evidence|push(es)? back|"
                       r"overblown|fine)\b")

BTC_TERMS = re.compile(r"\b(bitcoin|btc|satoshi|saylor|microstrategy|spot etfs?|ibit|halving)\b")
CRYPTO_TERMS = re.compile(r"\b(crypto\w*|digital assets?|stablecoins?|blockchain|sec|cftc|fed|"
                          r"federal reserve|etfs?|coinbase|binance)\b")

_BULL = [(re.compile(rf"\b(?:{p})(?!\w)", re.I), w) for p, w in BULLISH]
_BEAR = [(re.compile(rf"\b(?:{p})(?!\w)", re.I), w) for p, w in BEARISH]


def relevance(text: str) -> float:
    t = text.lower()
    if BTC_TERMS.search(t):
        return 1.0
    if CRYPTO_TERMS.search(t):
        return 0.5
    return 0.0


def _negated(text: str, start: int) -> bool:
    """A negation word within ~40 characters before the match flips it."""
    return bool(NEGATIONS.search(text[max(0, start - 40):start].lower()))


def _raw(text: str) -> tuple[float, list[str]]:
    total, hits = 0.0, []
    for patterns, sign in ((_BULL, 1), (_BEAR, -1)):
        for rx, w in patterns:
            m = rx.search(text)
            if not m:
                continue
            value = sign * w * (-0.5 if _negated(text, m.start()) else 1.0)
            total += value
            hits.append(f"{m.group(0).lower()}{'(neg)' if value * sign < 0 else ''}")
    return total, hits


def score_text(title: str, summary: str = "") -> tuple[float, list[str]]:
    """Score in -1..+1 (title counts double vs summary) and the matched words."""
    t_score, t_hits = _raw(title)
    s_score, s_hits = _raw(summary) if summary else (0.0, [])
    return math.tanh(t_score + 0.5 * s_score), t_hits + s_hits


@dataclass
class ScoredNews:
    item: NewsItem
    score: float
    relevance: float
    weight: float
    hits: list[str]
    method: str = "lexicon"     # "ai" when scored by the LLM classifier


def _norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def score_news(items: list[NewsItem], now_ms: int, lookback_hours: float = 24,
               half_life_hours: float = 6, classifier=None,
               min_ai_relevance: float = 0.2) -> tuple[float, list[ScoredNews]]:
    """Time-decayed, relevance-weighted average headline score (-1..+1).

    With a `classifier` (see llm_news.py) headlines are scored by the LLM where
    possible; anything it could not score falls back to the word list.
    """
    seen: set[str] = set()
    fresh: list[tuple[NewsItem, float]] = []
    for it in items:
        age_h = (now_ms - it.published_ms) / 3_600_000
        key = _norm_title(it.title)
        if age_h > lookback_hours or age_h < -1 or key in seen:
            continue
        seen.add(key)
        fresh.append((it, age_h))

    ai: dict[str, tuple[float, float]] = {}
    if classifier is not None and fresh:
        try:
            ai = classifier.classify([(it.title, it.summary) for it, _ in fresh])
        except Exception:   # never let the optional classifier break scoring
            ai = {}

    scored: list[ScoredNews] = []
    for it, age_h in fresh:
        decay = 0.5 ** (max(age_h, 0) / half_life_hours)
        if it.title in ai:
            s, rel = ai[it.title]
            if rel < min_ai_relevance:
                continue
            scored.append(ScoredNews(it, s, rel, rel * decay, [], "ai"))
            continue
        rel = relevance(f"{it.title} {it.summary}")
        if rel == 0:
            continue
        s, hits = score_text(it.title, it.summary)
        scored.append(ScoredNews(it, s, rel, rel * decay, hits))
    total_w = sum(n.weight for n in scored)
    avg = sum(n.score * n.weight for n in scored) / total_w if total_w else 0.0
    return avg, scored
