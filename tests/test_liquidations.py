import json

import pandas as pd

from btcbot.agents.base import AgentResult
from btcbot.agents.liquidations import LiquidationAgent
from btcbot.config import DEFAULTS
from btcbot.liquidation_map import cluster_bins, estimate_levels
from btcbot.trader import trade_agent as ta
from btcbot.trader.models import AccountState, MarketContext
from btcbot.trader.risk import RiskManager

from .conftest import CLASSIC_CFG, NOW_MS, make_hub


def frame(rows):
    """rows: (high, low, close, oi, taker_share)"""
    return pd.DataFrame(rows, columns=["high", "low", "close", "oi", "taker_share"])


def test_new_oi_creates_levels_at_leverage_prices():
    df = frame([(100, 100, 100, 1000, 0.5), (100, 100, 100, 1100, 0.5)])
    levels = estimate_levels(df, {10: 1.0}, mmr=0.0)
    longs = [lv for lv in levels if lv.side == "long"]
    shorts = [lv for lv in levels if lv.side == "short"]
    assert abs(longs[0].price - 90) < 1e-9 and abs(shorts[0].price - 110) < 1e-9
    assert abs(longs[0].amount - 100) < 1e-9 and abs(shorts[0].amount - 100) < 1e-9


def test_taker_share_skews_long_short_split():
    df = frame([(100, 100, 100, 1000, 0.5), (100, 100, 100, 1100, 0.8)])
    levels = estimate_levels(df, {10: 1.0}, mmr=0.0)
    amt = {lv.side: lv.amount for lv in levels}
    assert amt["long"] > amt["short"]


def test_levels_removed_when_price_trades_through():
    df = frame([(100, 100, 100, 1000, 0.5), (100, 100, 100, 1100, 0.5),
                (100.5, 98.5, 99, 1100, 0.5)])        # low 98.5 hits the 100x long level (~99.4)
    levels = estimate_levels(df, {10: 0.5, 100: 0.5}, mmr=0.004)
    long_prices = sorted(round(lv.price, 1) for lv in levels if lv.side == "long")
    assert long_prices == [90.4]                        # only the 10x long level survives


def test_falling_oi_shrinks_positions():
    df = frame([(100, 100, 100, 1000, 0.5), (100, 100, 100, 1100, 0.5), (100, 100, 100, 550, 0.5)])
    levels = estimate_levels(df, {10: 1.0}, mmr=0.0)
    assert abs(sum(lv.amount for lv in levels) - 100) < 1e-6   # 200 * (550/1100)


def test_cluster_bins_split_above_below_and_range():
    df = frame([(100, 100, 100, 1000, 0.5), (100, 100, 100, 1100, 0.5)])
    levels = estimate_levels(df, {25: 0.5, 50: 0.5}, mmr=0.0)   # +-4% and +-2%
    above, below = cluster_bins(levels, 100, bin_pct=0.25, max_distance_pct=3)
    assert [round(p) for p, _ in above] == [102] and [round(p) for p, _ in below] == [98]


def test_agent_runs_on_market_data_and_is_json_safe():
    r = LiquidationAgent(make_hub(1), "BTCUSDT", DEFAULTS["agents"]["liquidations"]).run()
    assert r.ok, r.error
    assert r.details["clusters_above"] and r.details["clusters_below"]
    json.dumps(r.to_dict())


# ------------------------------------------------------------ Trade agent use
RISK = CLASSIC_CFG["risk"]
PRICE, ATR = 90_000.0, 600.0          # ATR stop = 900, ATR target = 1800 (2R)


def clusters(above=(), below=()):
    return {"clusters_above": [list(c) for c in above], "clusters_below": [list(c) for c in below],
            "total_above_btc": sum(a for _, a in above), "total_below_btc": sum(a for _, a in below)}


def test_take_profit_in_front_of_cluster():
    c = clusters(above=[(92_700.0, 500.0), (90_300.0, 50.0)], below=[(85_000.0, 100.0)])
    plan = RiskManager(RISK).build_plan("long", PRICE, ATR, 1000.0, c)
    front = PRICE * 0.0015
    assert abs(plan.take_profit - (92_700.0 - front)) < 1
    assert "liq-cluster 92,700" in plan.notes["tp_source"]


def test_cluster_too_close_keeps_atr_target():
    c = clusters(above=[(90_800.0, 500.0)], below=[(80_000.0, 10.0)])   # R:R < 1.5
    plan = RiskManager(RISK).build_plan("long", PRICE, ATR, 1000.0, c)
    assert plan.take_profit == PRICE + 1800 and plan.notes["tp_source"].startswith("2.0R")


def test_stop_moved_beyond_cluster_near_stop_and_risk_kept():
    base = RiskManager(RISK).build_plan("long", PRICE, ATR, 1000.0)
    c = clusters(below=[(88_900.0, 400.0)], above=[(99_000.0, 10.0)])   # just beyond ATR stop 89,100
    plan = RiskManager(RISK).build_plan("long", PRICE, ATR, 1000.0, c)
    assert plan.stop_loss < 88_900.0 and "liq-cluster" in plan.notes["sl_source"]
    assert plan.qty < base.qty                       # wider stop -> smaller position
    assert plan.risk_usdt <= 10.0 + 1e-6             # still max 1% risk


def test_stop_not_widened_beyond_cap():
    c = clusters(below=[(87_500.0, 400.0)])           # 2,500 away > 3 x ATR (1,800)
    plan = RiskManager(RISK).build_plan("long", PRICE, ATR, 1000.0, c)
    assert plan.stop_loss == PRICE - 900 and plan.notes["sl_source"] == "ATR"


def test_short_uses_clusters_below_as_target():
    c = clusters(below=[(87_300.0, 500.0)], above=[(95_000.0, 20.0)])
    plan = RiskManager(RISK).build_plan("short", PRICE, ATR, 1000.0, c)
    assert plan.take_profit < PRICE and "87,300" in plan.notes["tp_source"]


def test_trade_agent_passes_clusters_to_plan():
    names = ["trend", "derivatives", "open_interest", "orderflow", "sentiment"]
    results = [AgentResult(n, 60, 1) for n in names[:4]] + [AgentResult("sentiment", 0, 0)]
    results.append(AgentResult("liquidations", 40, 1, details=clusters(above=[(92_700.0, 500.0)])))
    agent = ta.TradeAgent(CLASSIC_CFG["trade_agent"], RiskManager(RISK))
    d = agent.decide(results, None, MarketContext(PRICE, ATR, NOW_MS), AccountState(1000.0))
    assert d.action == ta.OPEN_LONG and "liq-cluster" in d.plan.notes["tp_source"]
