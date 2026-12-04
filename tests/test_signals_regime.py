import numpy as np
import pandas as pd

from btcbot.agents.base import AgentResult
from btcbot.config import DEFAULTS, deep_merge
from btcbot.regime import Regime, RegimeDetector
from btcbot.signals import SignalFilter
from btcbot.trader import trade_agent as ta
from btcbot.trader.models import AccountState, MarketContext
from btcbot.trader.risk import RiskManager

from .conftest import CLASSIC_CFG, NOW_MS


def res(score, name="trend", threshold=30):
    sig = 1 if score >= threshold else -1 if score <= -threshold else 0
    return AgentResult(name, score, sig, threshold=threshold)


def run(f, scores):
    return [f.apply([res(s)])[0].signal for s in scores]


def test_confirmation_needed_before_flip():
    f = SignalFilter({"smoothing_alpha": 1.0, "exit_ratio": 1.0, "confirm_cycles": 2})
    assert run(f, [0, 50, 50, 50]) == [0, 0, 1, 1]


def test_single_spike_is_ignored():
    f = SignalFilter({"smoothing_alpha": 1.0, "exit_ratio": 1.0, "confirm_cycles": 2})
    assert run(f, [0, 80, 0, 0]) == [0, 0, 0, 0]


def test_hysteresis_keeps_signal_until_exit_level():
    f = SignalFilter({"smoothing_alpha": 1.0, "exit_ratio": 0.5, "confirm_cycles": 1})
    # enter at 30, stays +1 down to 15, drops below 15
    assert run(f, [40, 25, 16, 10]) == [1, 1, 1, 0]


def test_smoothing_dampens_score():
    f = SignalFilter({"smoothing_alpha": 0.5, "confirm_cycles": 1})
    f.apply([res(0)])
    out = f.apply([res(100)])[0]
    assert out.score == 50 and out.raw_score == 100


def test_disabled_filter_passthrough():
    f = SignalFilter({"enabled": False})
    r = res(80)
    assert f.apply([r])[0] is r


def trend_df(n=300, drift=0.004):
    close = 50_000 * np.exp(np.cumsum(np.full(n, drift)))
    return pd.DataFrame({"open": close, "high": close * 1.002, "low": close * 0.998, "close": close})


def test_regime_detects_trend_and_range():
    det = RegimeDetector({"adx_trend": 25, "adx_range": 20,
                          "weights": {"trend": {"trend": 1.5}, "range": {"trend": 0.5}},
                          "ignore_opposing_in_trend": ["liquidations"]})
    up = det.detect(trend_df())
    assert up.name == "trend" and up.direction == 1 and up.ignore_opposing == ["liquidations"]
    rng = np.random.default_rng(1)
    close = 50_000 + rng.normal(0, 30, 300).cumsum() * 0 + rng.normal(0, 100, 300)
    flat = pd.DataFrame({"open": close, "high": close + 50, "low": close - 50, "close": close})
    assert det.detect(flat).name == "range"
    weighted = RegimeDetector.apply([res(50)], up)
    assert weighted[0].weight == 1.5


def agent(extra=None):
    cfg = deep_merge(CLASSIC_CFG, {"trade_agent": extra or {}})
    return ta.TradeAgent(cfg["trade_agent"], RiskManager(cfg["risk"]))


def results(pairs):
    return [AgentResult(n, s * 60, s) for n, s in pairs]


GROUPS = {"groups": {"momentum": ["trend", "open_interest", "orderflow"],
                     "positioning": ["derivatives", "liquidations"], "sentiment": ["sentiment"]},
          "min_groups_agree": 2}
CTX = MarketContext(90_000.0, 600.0, NOW_MS)


def test_groups_block_correlated_votes():
    # 3 momentum agents agree, nothing else -> only 1 group -> no trade
    r = results([("trend", 1), ("open_interest", 1), ("orderflow", 1), ("derivatives", 0),
                 ("liquidations", 0), ("sentiment", 0)])
    d = agent(GROUPS).decide(r, None, CTX, AccountState(1000.0))
    assert d.action == ta.WAIT and "groups_agree" in d.reason
    r[3] = AgentResult("derivatives", 60, 1)
    assert agent(GROUPS).decide(r, None, CTX, AccountState(1000.0)).action == ta.OPEN_LONG


def test_trend_regime_ignores_contrarian_opposition():
    r = results([("trend", 1), ("open_interest", 1), ("orderflow", 1), ("derivatives", 1),
                 ("liquidations", -1), ("sentiment", 0)])
    a = agent({"long": {"max_opposing": 0}, "short": {"max_opposing": 0}, "min_groups_agree": 1})
    assert a.decide(r, None, CTX, AccountState(1000.0)).action == ta.WAIT
    up = Regime("trend", 1, ignore_opposing=["liquidations"])
    ctx = MarketContext(90_000.0, 600.0, NOW_MS, regime=up)
    assert a.decide(r, None, ctx, AccountState(1000.0)).action == ta.OPEN_LONG
    # but NOT for a trade against the trend
    down = Regime("trend", -1, ignore_opposing=["liquidations"])
    ctx = MarketContext(90_000.0, 600.0, NOW_MS, regime=down)
    assert a.decide(r, None, ctx, AccountState(1000.0)).action == ta.WAIT


def test_entry_block_and_signal_slot():
    r = results([(n, 1) for n in ["trend", "open_interest", "orderflow", "derivatives", "sentiment"]])
    blocked = MarketContext(90_000.0, 600.0, NOW_MS, entry_block="CPI over 20 min")
    assert agent().decide(r, None, blocked, AccountState(1000.0)).reason == "CPI over 20 min"
    between = MarketContext(90_000.0, 600.0, NOW_MS, signal_slot=False)
    assert "candle close" in agent().decide(r, None, between, AccountState(1000.0)).reason
