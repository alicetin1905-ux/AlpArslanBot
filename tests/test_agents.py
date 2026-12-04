import pandas as pd

from btcbot.agents import build_agents, score_to_signal
from btcbot.agents.base import Agent
from btcbot.indicators import atr, ema, rsi

from .conftest import make_hub


def test_score_to_signal():
    assert score_to_signal(50, 30) == 1
    assert score_to_signal(30, 30) == 1
    assert score_to_signal(29.9, 30) == 0
    assert score_to_signal(-31, 30) == -1


def test_indicators_basic():
    s = pd.Series(range(1, 101), dtype=float)
    assert ema(s, 10).iloc[-1] < 100
    assert rsi(s).iloc[-1] > 90
    df = pd.DataFrame({"high": s + 1, "low": s - 1, "close": s})
    assert abs(atr(df).iloc[-1] - 2.0) < 0.1


def run_all(trend, fng, cfg):
    return {r.name: r for r in (a.run() for a in build_agents(make_hub(trend, fng), cfg))}


def test_bull_market_all_agents_bullish(cfg):
    res = run_all(trend=1, fng=15, cfg=cfg)
    assert set(res) == {"trend", "derivatives", "open_interest", "orderflow", "sentiment", "liquidations"}
    for r in res.values():
        assert r.ok, r.error
        assert -100 <= r.score <= 100
        assert r.signal == 1, (r.name, r.score, r.details)


def test_bear_market_agents_bearish(cfg):
    res = run_all(trend=-1, fng=85, cfg=cfg)
    for r in res.values():
        assert r.ok, r.error
        assert r.signal == -1, (r.name, r.score, r.details)


def test_failing_agent_returns_not_ok():
    class Broken(Agent):
        name = "broken"

        def analyze(self):
            raise ConnectionError("timeout")

    r = Broken(make_hub(), "BTCUSDT", {}).run()
    assert not r.ok and r.signal == 0 and "timeout" in r.error


def test_disabled_agent_skipped(cfg):
    cfg["agents"]["sentiment"]["enabled"] = False
    names = [a.name for a in build_agents(make_hub(), cfg)]
    assert "sentiment" not in names and len(names) == 5
