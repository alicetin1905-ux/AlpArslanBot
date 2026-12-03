import time

import pytest

from btcbot.agents.sentiment import SentimentAgent
from btcbot.data.hub import DataHub
from btcbot.data.news import NewsItem, parse_feed
from btcbot.news_scoring import relevance, score_news, score_text

from .conftest import FakeMarket, FakeSentiment

RSS = b"""<?xml version="1.0"?><rss version="2.0"><channel>
<item><title>Bitcoin surges to record high as ETF inflows hit $1B</title>
<description>&lt;p&gt;Big &lt;b&gt;day&lt;/b&gt;&lt;/p&gt;</description>
<pubDate>Thu, 03 Dec 2026 22:27:13 +0000</pubDate><link>https://x/1</link></item>
<item><title>No date here</title></item>
</channel></rss>"""

ATOM = b"""<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">
<entry><title>Exchange hacked, $200M stolen</title><published>2026-12-03T20:00:00Z</published>
<link href="https://y/2"/><summary>crypto exchange drained</summary></entry></feed>"""


def test_parse_rss_and_atom():
    rss = parse_feed(RSS, "a")
    assert len(rss) == 1 and rss[0].summary == "Big day" and rss[0].link == "https://x/1"
    atom = parse_feed(ATOM, "b")
    assert atom[0].title.startswith("Exchange hacked") and atom[0].link == "https://y/2"
    assert atom[0].published_ms == 1796328000000


@pytest.mark.parametrize("title,sign", [
    ("Bitcoin surges to record high as ETF inflows hit $1B", 1),
    ("Strategy buys $500 million of bitcoin", 1),
    ("JPMorgan says bitcoin short covering has begun", 1),
    ("Bitcoin crashes to two-year low as liquidations top $2B", -1),
    ("Exchange hacked, $200M in BTC stolen", -1),
    ("Spot bitcoin ETFs see record outflows", -1),
    ("SEC sues crypto exchange over fraud", -1),
])
def test_headline_direction(title, sign):
    score, hits = score_text(title)
    assert score * sign > 0.3, (title, score, hits)


def test_negation_dampens():
    plain, _ = score_text("Bitcoin investors panic")
    negated, _ = score_text("No need to panic, bitcoin holders told")
    assert plain < 0 < negated


def test_no_partial_word_matches():
    assert score_text("Bitcoin fallout analysis")[0] == 0  # 'fall' inside 'fallout'


def test_relevance():
    assert relevance("Bitcoin price rises") == 1.0
    assert relevance("Stablecoin bill passes Senate") == 0.5
    assert relevance("Nvidia ships new GPU") == 0.0


def item(title, hours_ago, now):
    return NewsItem(title, "", int(now - hours_ago * 3_600_000), "test")


def test_score_news_decay_dedupe_and_filter():
    now = 1_796_256_000_000
    items = [
        item("Bitcoin surges to new high", 0.5, now),
        item("Bitcoin surges to new high!", 1, now),        # duplicate on another site
        item("Bitcoin crashes 10%", 20, now),               # old -> low weight
        item("Bitcoin crashes 20%", 30, now),               # outside lookback
        item("Nvidia stock plunges", 0.1, now),             # irrelevant
    ]
    avg, scored = score_news(items, now, lookback_hours=24, half_life_hours=6)
    assert len(scored) == 2
    assert avg > 0.5      # fresh bullish news dominates the old bearish one


class FakeNews:
    def __init__(self, titles=None, fail=False):
        self.titles, self.fail = titles or [], fail

    def headlines(self):
        if self.fail:
            raise ConnectionError("feeds down")
        now = time.time() * 1000
        return [NewsItem(t, "", int(now - i * 600_000), "fake") for i, t in enumerate(self.titles)]


BEARISH_NEWS = [f"Bitcoin crashes {i}% as liquidations soar" for i in range(5, 12)]
BULLISH_NEWS = [f"Bitcoin surges {i}% on record ETF inflows" for i in range(5, 12)]


def agent(fng, news, params=None):
    hub = DataHub(market=FakeMarket(), sentiment=FakeSentiment(fng), news=news)
    return SentimentAgent(hub, "BTCUSDT", params or {"threshold": 30})


def test_sentiment_combines_fng_and_news():
    only_fng = agent(50, None).run()                          # neutral F&G
    assert only_fng.signal == 0
    bear = agent(50, FakeNews(BEARISH_NEWS)).run()
    bull = agent(50, FakeNews(BULLISH_NEWS)).run()
    assert bear.signal == -1 and bull.signal == 1
    assert bull.details["news_articles"] == 7 and bull.details["top_bullish"]


def test_news_can_cancel_out_fear_greed():
    # extreme fear (contrarian bullish) but very bearish news -> roughly neutral
    r = agent(10, FakeNews(BEARISH_NEWS)).run()
    assert r.signal == 0 and r.details["fng_score"] > 0 > r.details["news_score"]


def test_news_failure_falls_back_to_fng():
    r = agent(15, FakeNews(fail=True)).run()
    assert r.ok and r.signal == 1 and "feeds down" in r.details["news_error"]


def test_too_few_articles_ignored():
    r = agent(50, FakeNews(BULLISH_NEWS[:2])).run()
    assert "news_score" not in r.details and "te weinig" in r.details["news_error"]


def test_news_disabled():
    r = agent(50, FakeNews(BULLISH_NEWS), {"threshold": 30, "news": {"enabled": False}}).run()
    assert "news_score" not in r.details and "news_error" not in r.details
