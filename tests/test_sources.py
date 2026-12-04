"""New data sources, agents, macro filter, AI news and evaluation - all offline."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd

from btcbot.agents.coinbase_premium import CoinbasePremiumAgent
from btcbot.agents.options import OptionsAgent, bs_delta, iv_at_delta, parse_instrument
from btcbot.data.exchanges import BybitPerp, CoinbaseSpot, DeribitOptions, OkxPerp
from btcbot.data.hub import DataHub
from btcbot.evaluate import evaluate, forward_returns, load_journal
from btcbot.llm_news import ClaudeHeadlineClassifier
from btcbot.macro import MacroCalendar
from btcbot.news_scoring import score_news

from .conftest import NOW_MS, FakeMarket, FakeSentiment


# ------------------------------------------------------------------ helpers
class FakeSession:
    def __init__(self, routes: dict):
        self.routes = routes          # url-substring -> payload (or callable(params))
        self.headers = {}
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        for key, payload in self.routes.items():
            if key in url:
                data = payload(params) if callable(payload) else payload
                return SimpleNamespace(status_code=200, json=lambda d=data: d, raise_for_status=lambda: None)
        raise AssertionError(f"unexpected url {url}")


# ---------------------------------------------------------------- exchanges
def test_okx_parsing():
    s = FakeSession({
        "funding-rate": {"code": "0", "data": [{"fundingRate": "0.00012"}]},
        "open-interest-history": {"code": "0", "data": [["1700000600000", "1", "250.5", "9"],
                                                         ["1700000000000", "1", "240.0", "9"]]},
        "liquidation-orders": {"code": "0", "data": [{"details": [
            {"ts": str(NOW_MS - 1000), "posSide": "long", "sz": "200", "bkPx": "89000"},
            {"ts": str(NOW_MS - 10 * 3_600_000), "posSide": "short", "sz": "50", "bkPx": "91000"}]}]},
    })
    okx = OkxPerp(session=s)
    assert okx.funding_rate() == 0.00012
    oi = okx.open_interest_hist("1h", 10)
    assert list(oi["oi"]) == [240.0, 250.5]                 # sorted oldest first
    liq = okx.liquidations(NOW_MS - 3_600_000)
    assert liq == [{"ts": NOW_MS - 1000, "side": "long", "btc": 2.0, "price": 89000.0}]


def test_okx_error_raises():
    okx = OkxPerp(session=FakeSession({"funding-rate": {"code": "50011", "msg": "rate limit"}}))
    try:
        okx.funding_rate()
    except RuntimeError as exc:
        assert "50011" in str(exc)
    else:
        raise AssertionError("expected error")


def test_bybit_coinbase_deribit_parsing():
    by = BybitPerp(session=FakeSession({
        "tickers": {"retCode": 0, "result": {"list": [{"fundingRate": "-0.0001"}]}},
        "open-interest": {"retCode": 0, "result": {"list": [{"timestamp": "2", "openInterest": "5"},
                                                             {"timestamp": "1", "openInterest": "4"}]}},
    }))
    assert by.funding_rate() == -0.0001
    assert list(by.open_interest_hist()["oi"]) == [4.0, 5.0]

    cb = CoinbaseSpot(session=FakeSession({"candles": [[1700000900, 1, 3, 2, 2.5, 10],
                                                       [1700000000, 1, 3, 2, 2.4, 10]]}))
    df = cb.candles("15m")
    assert list(df["open_time"]) == [1700000000000, 1700000900000] and df["close"].iloc[-1] == 2.5

    de = DeribitOptions(session=FakeSession({
        "get_book_summary": {"result": [{"instrument_name": "BTC-26MAR27-90000-C"}]},
        "volatility_index": {"result": {"data": [[2, 1, 1, 1, 50.0], [1, 1, 1, 1, 48.0]]}},
    }))
    assert de.book_summary()[0]["instrument_name"].endswith("-C")
    assert list(de.dvol(0, 1)["close"]) == [48.0, 50.0]


# ------------------------------------------------------- coinbase premium agent
class FakeCoinbase:
    def __init__(self, premium_pct_series):
        self.prem = premium_pct_series

    def candles(self, interval="15m"):
        n = len(self.prem)
        t = NOW_MS - 900_000 * np.arange(1, n + 1)[::-1]
        close = 90_000 * (1 + np.asarray(self.prem) / 100)
        return pd.DataFrame({"open_time": t.astype("int64"), "low": close, "high": close, "open": close,
                             "close": close, "volume": 1.0})


class FlatSpot:
    def klines(self, interval, limit=500):
        t = NOW_MS - 900_000 * np.arange(1, limit + 1)[::-1]
        return pd.DataFrame({"open_time": t.astype("int64"), "close": 90_000.0,
                             "close_time": (t + 899_999).astype("int64")})


def _premium_hub(series):
    return DataHub(market=FakeMarket(), sentiment=FakeSentiment(), spot=FlatSpot(),
                   coinbase=FakeCoinbase(series), clock=lambda: NOW_MS)


def test_coinbase_premium_direction():
    rng = np.random.default_rng(0)
    base = list(rng.normal(-0.02, 0.01, 200))
    up = CoinbasePremiumAgent(_premium_hub(base + [0.06] * 4), "BTCUSDT", {}).run()
    down = CoinbasePremiumAgent(_premium_hub(base + [-0.10] * 4), "BTCUSDT", {}).run()
    assert up.ok and down.ok, (up.error, down.error)
    assert up.signal == 1 and down.signal == -1
    assert up.details["premium_pct"] > 0 > down.details["premium_pct"]


def test_coinbase_premium_without_source_is_not_ok():
    r = CoinbasePremiumAgent(DataHub(market=FakeMarket(), sentiment=FakeSentiment()), "BTCUSDT", {}).run()
    assert not r.ok and "Coinbase" in r.error


# ------------------------------------------------------------- options agent
def test_option_helpers():
    exp, strike, kind = parse_instrument("BTC-26MAR27-40000-C")
    assert strike == 40000 and kind == "C"
    assert parse_instrument("BTC-PERPETUAL") is None
    assert abs(bs_delta(100, 100, 0.1, 0.5, "C") - 0.53) < 0.02
    assert bs_delta(100, 100, 0.1, 0.5, "P") < 0
    assert iv_at_delta([(0.2, 50), (0.3, 60)], 0.25) == 55


class FakeOptions:
    def __init__(self, put_skew: float, put_volume: float, dvol_change: float):
        self.put_skew, self.put_volume, self.dvol_change = put_skew, put_volume, dvol_change

    def book_summary(self):
        from datetime import datetime, timezone
        exp = datetime.fromtimestamp((NOW_MS + 20 * 86_400_000) / 1000, tz=timezone.utc)
        tag = f"{exp.day}{exp.strftime('%b').upper()}{exp.strftime('%y')}"
        out = []
        for k in range(70_000, 112_000, 2_000):
            for kind in ("C", "P"):
                iv = 50 + (self.put_skew if kind == "P" and k < 90_000 else 0)
                out.append({"instrument_name": f"BTC-{tag}-{k}-{kind}", "mark_iv": iv,
                            "underlying_price": 90_000, "open_interest": 10,
                            "volume": self.put_volume if kind == "P" else 10})
        return out

    def dvol(self, start, end, resolution=3600):
        close = np.linspace(50, 50 * (1 + self.dvol_change / 100), 49)
        return pd.DataFrame({"timestamp": np.arange(49), "close": close})


def _options(put_skew, put_volume, dvol_change):
    hub = DataHub(market=FakeMarket(), sentiment=FakeSentiment(),
                  options=FakeOptions(put_skew, put_volume, dvol_change), clock=lambda: NOW_MS)
    return OptionsAgent(hub, "BTCUSDT", {}).run()


def test_options_fear_is_bearish_and_call_demand_bullish():
    fear = _options(put_skew=12, put_volume=25, dvol_change=30)
    greed = _options(put_skew=-8, put_volume=3, dvol_change=-15)
    assert fear.ok and greed.ok, (fear.error, greed.error)
    assert fear.signal == -1 and fear.details["skew_25d"] > 5
    assert greed.signal == 1 and greed.details["put_call_volume_ratio"] < 0.5
    json.dumps(fear.to_dict())   # journal-safe


# ---------------------------------------------------------------- macro
def test_macro_manual_event_blocks_entries(tmp_path):
    cal = MacroCalendar({"use_forexfactory": False, "cache_file": str(tmp_path / "m.json"),
                         "events": [{"title": "CPI", "time": "2026-12-10T13:30:00Z"}]})
    ev_ms = cal.events()[0].time_ms
    assert cal.entry_block(ev_ms - 10 * 60_000) and "CPI" in cal.entry_block(ev_ms - 10 * 60_000)
    assert cal.entry_block(ev_ms + 20 * 60_000)
    assert cal.entry_block(ev_ms - 45 * 60_000) is None
    assert cal.entry_block(ev_ms + 45 * 60_000) is None
    assert [e.title for e in cal.upcoming(ev_ms - 3_600_000)] == ["CPI"]


def test_macro_feed_filters_country_and_impact(tmp_path):
    feed = [{"title": "Non-Farm Employment Change", "country": "USD", "impact": "High",
             "date": "2026-12-04T08:30:00-05:00"},
            {"title": "German PMI", "country": "EUR", "impact": "High", "date": "2026-12-04T09:00:00+01:00"},
            {"title": "Crude Oil Inventories", "country": "USD", "impact": "Medium",
             "date": "2026-12-04T10:30:00-05:00"}]
    cal = MacroCalendar({"cache_file": str(tmp_path / "m.json")}, session=FakeSession({"faireconomy": feed}))
    events = cal.events()
    assert [e.title for e in events] == ["Non-Farm Employment Change"]
    assert events[0].time_ms == 1_796_391_000_000            # 13:30 UTC
    # cached on disk: a second calendar does not hit the network
    cal2 = MacroCalendar({"cache_file": str(tmp_path / "m.json")}, session=FakeSession({}))
    assert len(cal2.events()) == 1


# ------------------------------------------------------------- AI news
class FakeClient:
    def __init__(self, scores, stop_reason="end_turn"):
        self.scores, self.stop_reason, self.calls = scores, stop_reason, 0
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.calls += 1
        assert kw["output_config"]["format"]["type"] == "json_schema"
        n = kw["messages"][0]["content"].count("\n")
        items = [{"id": i, "score": self.scores[i % len(self.scores)], "btc_relevance": 0.9, "reason": "x"}
                 for i in range(n)]
        return SimpleNamespace(stop_reason=self.stop_reason,
                               content=[SimpleNamespace(type="text", text=json.dumps({"items": items}))])


def test_claude_classifier_caches(tmp_path):
    client = FakeClient([0.8, -0.6])
    clf = ClaudeHeadlineClassifier(cache_path=tmp_path / "c.json", client=client)
    out = clf.classify([("BlackRock buys bitcoin", ""), ("Exchange hacked", "")])
    assert out["BlackRock buys bitcoin"] == (0.8, 0.9) and out["Exchange hacked"][0] == -0.6
    clf.classify([("BlackRock buys bitcoin", "")])
    assert client.calls == 1                                   # second time from cache
    clf2 = ClaudeHeadlineClassifier(cache_path=tmp_path / "c.json", client=FakeClient([0.0]))
    assert clf2.classify([("Exchange hacked", "")])["Exchange hacked"][0] == -0.6


def test_claude_classifier_refusal_and_auth_error(tmp_path):
    clf = ClaudeHeadlineClassifier(cache_path=tmp_path / "c.json", client=FakeClient([1.0], "refusal"))
    assert clf.classify([("x", "")]) == {}

    class AuthenticationError(Exception):
        pass

    def boom(**kw):
        raise AuthenticationError("invalid x-api-key")
    bad = ClaudeHeadlineClassifier(cache_path=tmp_path / "d.json",
                                   client=SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=boom))))
    assert bad.classify([("x", "")]) == {} and bad.disabled_reason


def test_score_news_uses_classifier_over_lexicon(tmp_path):
    from btcbot.data.news import NewsItem
    items = [NewsItem(f"Bitcoin crash fears fade, part {i}", "", NOW_MS - 60_000, "s") for i in range(6)]
    _, lex = score_news(items, NOW_MS, 24, 6)
    assert all(s.method == "lexicon" for s in lex)
    clf = ClaudeHeadlineClassifier(cache_path=tmp_path / "c.json", client=FakeClient([0.7]))
    avg, scored = score_news(items, NOW_MS, 24, 6, classifier=clf)
    assert scored and all(s.method == "ai" for s in scored)
    assert avg > 0 and all(s.score > 0 for s in scored)        # AI judges the meaning, not "crash"


# ------------------------------------------------------------- evaluation
def _journal(tmp_path, n=600, seed=0):
    rng = np.random.default_rng(seed)
    price = 90_000 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    fwd = np.r_[np.log(price[16:] / price[:-16]), np.zeros(16)]          # 16 x 15m = 4h ahead
    good = np.clip(fwd / fwd.std() * 40 + rng.normal(0, 15, n), -100, 100)
    noise = rng.normal(0, 40, n)
    path = tmp_path / "j.jsonl"
    with open(path, "w") as fh:
        for i in range(n):
            ag = [{"name": "good", "score": float(good[i]), "signal": int(np.sign(good[i]) * (abs(good[i]) >= 30)),
                   "ok": True, "threshold": 30},
                  {"name": "noise", "score": float(noise[i]), "signal": int(np.sign(noise[i]) * (abs(noise[i]) >= 30)),
                   "ok": True, "threshold": 30},
                  {"name": "copy", "score": float(good[i] * 0.9), "signal": 0, "ok": True, "threshold": 30}]
            fh.write(json.dumps({"ts": NOW_MS + i * 900_000, "price": float(price[i]), "agents": ag,
                                 "decision": {"weighted_score": float(good[i])}}) + "\n")
    return path


def test_forward_returns():
    df = pd.DataFrame({"ts": [0, 3_600_000, 7_200_000], "price": [100.0, 110.0, 99.0]})
    r = forward_returns(df, "1h")
    assert math.isclose(r[0], 10.0) and math.isclose(r[1], -10.0) and math.isnan(r[2])


def test_evaluate_finds_predictive_agent(tmp_path):
    rep = evaluate(load_journal(_journal(tmp_path)), horizons=("1h", "4h"), main="4h")
    good, noise = rep["agents"]["good"]["horizons"]["4h"], rep["agents"]["noise"]["horizons"]["4h"]
    assert good["ic"] > 0.3 and good["t"] > 2
    assert abs(noise["ic"]) < 0.15
    assert good["signal_hit_rate"] > 0.6
    assert rep["suggested_weights"]["good"] > rep["suggested_weights"]["noise"]
    assert any({p["a"], p["b"]} == {"good", "copy"} for p in rep["redundant_pairs"])
    assert rep["weighted_score"]["4h"]["ic"] > 0.3


# ------------------------------------------------- OI flush / CVD divergence
class FlushMarket(FakeMarket):
    """Price dumps hard in the last 12h while open interest collapses."""

    def open_interest_hist(self, symbol, period="1h", limit=30):
        rng = np.random.default_rng(5)
        oi = 80_000 * np.exp(np.cumsum(rng.normal(0, 0.003, limit)))
        oi[-12:] = oi[-13] * np.linspace(0.99, 0.85, 12)
        return pd.DataFrame({"sumOpenInterest": oi, "timestamp": NOW_MS - 3_600_000 * np.arange(limit)[::-1]})

    def klines(self, symbol, interval, limit=200):
        df = super().klines(symbol, interval, limit)
        rng = np.random.default_rng(6)
        close = 90_000 * np.exp(np.cumsum(rng.normal(0, 0.003, limit)))
        close[-12:] = close[-13] * np.linspace(0.99, 0.90, 12)
        df["close"] = close
        df["close_time"] = df["close_time"] - 3_600_000    # all closed
        return df


def test_oi_flush_after_dump_is_bullish():
    from btcbot.agents.open_interest import OpenInterestAgent
    hub = DataHub(market=FlushMarket(trend=0), sentiment=FakeSentiment(), clock=lambda: NOW_MS)
    r = OpenInterestAgent(hub, "BTCUSDT", {"history": 300}).run()
    assert r.ok, r.error
    assert "capitulatie" in r.details["regime"] and r.score > 0


def test_cvd_divergence():
    from btcbot.agents.orderflow import OrderFlowAgent
    agent = OrderFlowAgent(DataHub(market=FakeMarket(), sentiment=FakeSentiment()), "BTCUSDT", {})
    n = 48
    high = np.r_[np.linspace(100, 110, n // 2), np.linspace(105, 112, n // 2)]   # higher high
    buy = np.r_[np.full(n // 2, 70.0), np.full(n // 2, 40.0)]                    # but buying fades
    df = pd.DataFrame({"high": high, "low": high - 2, "volume": 100.0, "taker_buy_base": buy})
    assert agent._divergence(df) == -1.0
    low = np.r_[np.linspace(100, 90, n // 2), np.linspace(95, 88, n // 2)]       # lower low
    sell = np.r_[np.full(n // 2, 30.0), np.full(n // 2, 60.0)]                   # but selling dries up
    df = pd.DataFrame({"high": low + 2, "low": low, "volume": 100.0, "taker_buy_base": sell})
    assert agent._divergence(df) == 1.0
