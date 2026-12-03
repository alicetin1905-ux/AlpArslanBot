import json

import pandas as pd

from btcbot.brokers.base import StateStore
from btcbot.brokers.paper import PaperBroker
from btcbot.engine import Engine
from btcbot.trader.models import MarketContext, TradePlan

from .conftest import NOW_MS, make_hub


def broker(tmp_path, **kw):
    return PaperBroker(StateStore(tmp_path / "s.json"), 1000.0, fee_rate=0.0005, slippage_bps=0, **kw)


PLAN = TradePlan("long", 0.01, 90_000.0, 89_000.0, 92_000.0, 1, 10.0)


def candles(rows):
    return pd.DataFrame(rows, columns=["open_time", "high", "low", "close"])


def test_paper_take_profit(tmp_path):
    b = broker(tmp_path)
    b.open(PLAN, MarketContext(90_000.0, 600, NOW_MS))
    ctx = MarketContext(91_000.0, 600, NOW_MS + 180_000)
    closed = b.sync(ctx, candles([[NOW_MS + 60_000, 92_100, 90_500, 91_000]]))
    assert closed and closed[0].reason == "take_profit"
    assert abs(closed[0].pnl - (20.0 - closed[0].fees)) < 1e-6
    assert b.position is None and b.equity() > 1000


def test_paper_stop_wins_when_both_hit(tmp_path):
    b = broker(tmp_path)
    b.open(PLAN, MarketContext(90_000.0, 600, NOW_MS))
    closed = b.sync(MarketContext(90_000.0, 600, NOW_MS + 120_000),
                    candles([[NOW_MS + 60_000, 92_500, 88_500, 90_000]]))
    assert closed[0].reason == "stop_loss" and closed[0].pnl < 0


def test_paper_state_persists(tmp_path):
    b = broker(tmp_path)
    b.open(PLAN, MarketContext(90_000.0, 600, NOW_MS))
    b2 = broker(tmp_path)
    assert b2.position and b2.position.entry_price == 90_000.0
    assert b2.equity() < 1000  # entry fee paid


def test_engine_full_cycle_opens_and_logs(cfg):
    eng = Engine(cfg, hub=make_hub(trend=1, fng=15), clock=lambda: NOW_MS)
    rec = eng.cycle(execute=True)
    assert rec["decision"]["action"] == "OPEN_LONG", rec["decision"]
    assert rec["position"]["side"] == "long"
    lines = open(cfg["paths"]["journal_file"]).read().splitlines()
    assert json.loads(lines[-1])["decision"]["votes_long"] == 6

    # next cycle with bearish agents -> close
    eng.hub = make_hub(trend=-1, fng=85)
    for a in eng.agents:
        a.hub = eng.hub
    # signal filter: the flip needs confirmation, so not on the very first bearish cycle
    actions = [eng.cycle(execute=True)["decision"]["action"] for _ in range(4)]
    assert actions[0] == "HOLD" and "CLOSE" in actions, actions
    assert eng.broker.position is None


def test_once_does_not_trade(cfg):
    eng = Engine(cfg, hub=make_hub(trend=1, fng=15), clock=lambda: NOW_MS)
    rec = eng.cycle(execute=False)
    assert rec["decision"]["action"] == "OPEN_LONG" and rec["position"] is None
