from btcbot.agents.base import AgentResult
from btcbot.trader import trade_agent as ta
from btcbot.trader.models import AccountState, MarketContext, Position
from btcbot.trader.risk import RiskManager

from .conftest import NOW_MS

NAMES = ["trend", "derivatives", "open_interest", "orderflow", "sentiment"]


def results(signals, scores=None, ok=None):
    scores = scores or [s * 60 for s in signals]
    ok = ok or [True] * len(signals)
    return [AgentResult(n, sc, sg, 1.0, o) for n, sg, sc, o in zip(NAMES, signals, scores, ok)]


def agent(cfg):
    return ta.TradeAgent(cfg["trade_agent"], RiskManager(cfg["risk"]))


CTX = MarketContext(price=90_000.0, atr=600.0, now_ms=NOW_MS)
ACC = AccountState(equity=1000.0)


def test_open_long_when_consensus(cfg):
    d = agent(cfg).decide(results([1, 1, 1, 0, 0]), None, CTX, ACC)
    assert d.action == ta.OPEN_LONG
    p = d.plan
    assert p.stop_loss < CTX.price < p.take_profit
    # risk ~1% of equity
    assert p.risk_usdt <= 10.0 + 1e-6
    assert abs((p.take_profit - p.entry_price) - 2 * (p.entry_price - p.stop_loss)) < 1


def test_open_short_when_consensus(cfg):
    d = agent(cfg).decide(results([-1, -1, -1, -1, 0]), None, CTX, ACC)
    assert d.action == ta.OPEN_SHORT
    assert d.plan.take_profit < CTX.price < d.plan.stop_loss


def test_no_trade_with_opposing_vote(cfg):
    cfg["trade_agent"]["long"]["max_opposing"] = 0
    d = agent(cfg).decide(results([1, 1, 1, 1, -1]), None, CTX, ACC)
    assert d.action == ta.WAIT and "few_opposing" in d.reason
    cfg["trade_agent"]["long"]["max_opposing"] = 1   # default: 1 dissenter allowed
    assert agent(cfg).decide(results([1, 1, 1, 1, -1]), None, CTX, ACC).action == ta.OPEN_LONG


def test_veto_agent_blocks(cfg):
    cfg["trade_agent"]["long"]["max_opposing"] = 1
    d = agent(cfg).decide(results([-1, 1, 1, 1, 1]), None, CTX, ACC)
    assert d.action == ta.WAIT and "no_veto" in d.reason


def test_not_enough_votes(cfg):
    d = agent(cfg).decide(results([1, 1, 0, 0, 0]), None, CTX, ACC)
    assert d.action == ta.WAIT and "enough_votes" in d.reason


def test_weighted_score_too_low(cfg):
    d = agent(cfg).decide(results([1, 1, 1, 0, 0], scores=[31, 31, 31, -20, -20]), None, CTX, ACC)
    assert d.action == ta.WAIT and "weighted_score" in d.reason


def test_too_few_agents_ok(cfg):
    d = agent(cfg).decide(results([1, 1, 1, 0, 0], ok=[True, True, True, False, False]), None, CTX, ACC)
    assert d.action == ta.WAIT and "Te weinig" in d.reason


def test_daily_loss_limit(cfg):
    acc = AccountState(equity=965.0, pnl_today=-35.0)
    d = agent(cfg).decide(results([1, 1, 1, 1, 1]), None, CTX, acc)
    assert d.action == ta.WAIT and "verlieslimiet" in d.reason


def test_cooldown(cfg):
    acc = AccountState(equity=1000.0, last_close_ms=NOW_MS - 10 * 60_000)
    d = agent(cfg).decide(results([1, 1, 1, 1, 1]), None, CTX, acc)
    assert d.action == ta.WAIT and "Cooldown" in d.reason


def pos(side="long", entry=90_000.0, stop=89_000.0, tp=92_000.0):
    return Position(side, 0.01, entry, stop, tp, stop, 2, NOW_MS - 3_600_000)


def test_close_when_agents_flip(cfg):
    d = agent(cfg).decide(results([-1, -1, -1, 0, 0]), pos(), CTX, ACC)
    assert d.action == ta.CLOSE


def test_hold_position(cfg):
    d = agent(cfg).decide(results([1, 0, 0, 0, -1]), pos(), CTX, ACC)
    assert d.action == ta.HOLD


def test_move_stop_to_breakeven(cfg):
    ctx = MarketContext(price=91_100.0, atr=600.0, now_ms=NOW_MS)
    d = agent(cfg).decide(results([1, 1, 0, 0, 0]), pos(), ctx, ACC)
    assert d.action == ta.MOVE_STOP and d.new_stop == 90_000.0


def test_leverage_cap(cfg):
    plan = RiskManager(cfg["risk"]).build_plan("long", 90_000.0, 10.0, 1000.0)  # tiny ATR
    assert plan.qty * plan.entry_price <= 1000.0 * cfg["risk"]["max_leverage"] + 1
    assert plan.leverage <= cfg["risk"]["max_leverage"]
