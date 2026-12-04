"""Costs (funding, slippage, maker fee), exits (partial, trailing, time stop),
sizing (conviction, loss streak, weekly limit), limit entries and dashboard controls."""
import pandas as pd
import pytest

from btcbot.agents.base import AgentResult
from btcbot.brokers.base import MemoryStore, StateStore
from btcbot.brokers.paper import PaperBroker
from btcbot.config import DEFAULTS, deep_merge
from btcbot.engine import Engine
from btcbot.trader import trade_agent as ta
from btcbot.trader.models import AccountState, ClosedTrade, MarketContext, Position, TradePlan
from btcbot.trader.risk import RiskManager

from .conftest import NOW_MS, make_hub

H = 3_600_000
T0 = (NOW_MS // (8 * H)) * 8 * H + H          # 1h after a funding time


def broker(**kw):
    args = dict(fee_rate=0.0005, slippage_bps=0, maker_fee_rate=0.0002)
    args.update(kw)
    return PaperBroker(MemoryStore(), 1000.0, **args)


def candles(rows):
    return pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close"])


def plan(**kw):
    p = dict(side="long", qty=0.01, entry_price=90_000.0, stop_loss=89_000.0, take_profit=92_000.0,
             leverage=1, risk_usdt=10.0)
    p.update(kw)
    return TradePlan(**p)


# ------------------------------------------------------------------ costs
def test_funding_charged_every_8h():
    b = broker(fee_rate=0.0, maker_fee_rate=0.0)
    b.open(plan(), MarketContext(90_000.0, 600, T0))
    ctx = MarketContext(90_000.0, 600, T0 + 16 * H, funding_rate=0.0001)   # crosses 2 funding times
    b.sync(ctx, None)
    assert b.position.funding_paid == pytest.approx(2 * 0.01 * 90_000 * 0.0001)
    assert b.equity() == pytest.approx(1000 - 0.18)
    t = b.close(ctx, "test")
    assert t.funding == pytest.approx(0.18) and t.pnl == pytest.approx(-0.18)


def test_short_receives_positive_funding():
    b = broker(fee_rate=0.0, maker_fee_rate=0.0)
    b.open(plan(side="short", stop_loss=91_000.0, take_profit=88_000.0), MarketContext(90_000.0, 600, T0))
    b.sync(MarketContext(90_000.0, 600, T0 + 8 * H, funding_rate=0.0002), None)
    assert b.equity() == pytest.approx(1000 + 0.18)


def test_slippage_grows_with_atr_and_size():
    b = broker(slippage_bps=1, slippage_atr_frac=0.03, slippage_per_million=2)
    calm = b.slippage_frac(90_000, 0.01, atr=300)
    wild = b.slippage_frac(90_000, 0.01, atr=1800)
    big = b.slippage_frac(90_000, 50, atr=300)
    assert calm < wild and calm < big
    assert calm == pytest.approx((1 + 0.03 * 300 / 90_000 * 1e4 + 2 * 900 / 1e6) / 1e4)


def test_take_profit_is_maker_without_slippage_stop_is_taker_with_slippage():
    b = broker(slippage_bps=10)
    b.open(plan(), MarketContext(90_000.0, 600, NOW_MS))
    entry = b.position.entry_price
    assert entry == pytest.approx(90_090.0)                     # market entry slipped 10 bps
    tp = b.sync(MarketContext(91_000.0, 600, NOW_MS + 120_000),
                candles([[NOW_MS + 60_000, 91_000, 92_100, 90_900, 91_000]]))[0]
    assert tp.exit_price == 92_000.0                              # limit: exact price
    assert tp.fees == pytest.approx(entry * 0.01 * 0.0005 + 92_000 * 0.01 * 0.0002, abs=1e-4)

    b2 = broker(slippage_bps=10)
    b2.open(plan(), MarketContext(90_000.0, 600, NOW_MS))
    sl = b2.sync(MarketContext(89_000.0, 600, NOW_MS + 120_000),
                 candles([[NOW_MS + 60_000, 89_500, 89_600, 88_900, 89_000]]))[0]
    assert sl.reason == "stop_loss" and sl.exit_price == pytest.approx(89_000 * 0.999)


# ------------------------------------------------------------------ exits
def test_partial_take_profit_then_take_profit():
    b = broker(fee_rate=0.0, maker_fee_rate=0.0)
    b.open(plan(qty=0.02, partial_tp=91_000.0, partial_qty=0.01), MarketContext(90_000.0, 600, NOW_MS))
    out = b.sync(MarketContext(91_100.0, 600, NOW_MS + 120_000),
                 candles([[NOW_MS + 60_000, 90_000, 91_200, 89_900, 91_100]]))
    assert len(out) == 1 and out[0].partial and out[0].reason == "partial_tp"
    assert out[0].pnl == pytest.approx(10.0) and b.position.qty == pytest.approx(0.01)
    assert b.position.partial_done
    out = b.sync(MarketContext(92_000.0, 600, NOW_MS + 240_000),
                 candles([[NOW_MS + 180_000, 91_100, 92_100, 91_000, 92_000]]))
    assert out[0].reason == "take_profit" and not out[0].partial
    assert b.equity() == pytest.approx(1000 + 10 + 20)
    assert sum(t.pnl for t in b.trades) == pytest.approx(30)


def _pos(**kw):
    p = dict(side="long", qty=0.01, entry_price=90_000.0, stop_loss=89_100.0, take_profit=93_600.0,
             initial_stop=89_100.0, leverage=1, opened_at=NOW_MS, best_price=90_000.0)
    p.update(kw)
    return Position(**p)


def agent(extra=None):
    cfg = deep_merge(DEFAULTS, extra or {})
    return ta.TradeAgent(cfg["trade_agent"], RiskManager(cfg["risk"]))


NEUTRAL = [AgentResult(n, 0, 0) for n in ["trend", "derivatives", "open_interest", "orderflow", "sentiment"]]


def test_trailing_stop_follows_best_price():
    a = agent()
    pos = _pos(best_price=91_500.0, breakeven_done=True, stop_loss=90_000.0)   # +1.67R reached
    d = a.decide(NEUTRAL, pos, MarketContext(91_400.0, 300.0, NOW_MS + H), AccountState(1000))
    assert d.action == ta.MOVE_STOP and d.new_stop == 90_900.0                   # 91500 - 2 x 300
    # not before activation (1.5R)
    pos = _pos(best_price=91_000.0)
    d = a.decide(NEUTRAL, pos, MarketContext(90_950.0, 300.0, NOW_MS + H), AccountState(1000))
    assert d.action == ta.MOVE_STOP and d.new_stop == 90_000.0                   # only break-even (1R)


def test_time_stop_closes_stale_trade():
    a = agent()
    d = a.decide(NEUTRAL, _pos(), MarketContext(90_100.0, 300.0, NOW_MS + 25 * H), AccountState(1000))
    assert d.action == ta.CLOSE and "Tijdstop" in d.reason
    d = a.decide(NEUTRAL, _pos(), MarketContext(90_100.0, 300.0, NOW_MS + 5 * H), AccountState(1000))
    assert d.action == ta.HOLD


def test_breakeven_after_partial():
    a = agent()
    pos = _pos(partial_done=True)
    d = a.decide(NEUTRAL, pos, MarketContext(90_300.0, 600.0, NOW_MS + H), AccountState(1000))
    assert d.action == ta.MOVE_STOP and d.new_stop == 90_000.0


def test_plan_has_partial_and_runner_target():
    rm = RiskManager(DEFAULTS["risk"])
    p = rm.build_plan("long", 90_000.0, 600.0, 10_000.0)
    stop_dist = 90_000 - p.stop_loss
    assert p.partial_tp == pytest.approx(90_000 + stop_dist, abs=0.1)
    assert p.partial_qty == pytest.approx(round(p.qty * 0.5 - 0.0005, 3), abs=0.001)
    assert p.take_profit == pytest.approx(90_000 + 4 * stop_dist, abs=0.1)        # runner 4R


# ----------------------------------------------------------------- sizing
def test_risk_multiplier_conviction_and_loss_streak():
    rm = RiskManager(DEFAULTS["risk"])
    assert rm.risk_multiplier(0.0, 0)[0] == pytest.approx(0.5)
    assert rm.risk_multiplier(1.0, 0)[0] == pytest.approx(1.5)
    assert rm.risk_multiplier(1.0, 3)[0] == pytest.approx(0.75)
    p1 = rm.build_plan("long", 90_000.0, 600.0, 10_000.0, risk_mult=1.0)
    p2 = rm.build_plan("long", 90_000.0, 600.0, 10_000.0, risk_mult=0.5)
    assert p2.risk_usdt == pytest.approx(p1.risk_usdt / 2, rel=0.05)


def test_loss_streak_counts_positions_not_partials(tmp_path):
    b = PaperBroker(StateStore(tmp_path / "s.json"), 1000.0)
    mk = lambda pnl, opened, closed, partial=False: ClosedTrade("long", 0.01, 1, 1, pnl, 0, "x", opened,  # noqa: E731
                                                                closed, partial=partial)
    b.trades = [mk(-5, 1, 2), mk(-5, 3, 4), mk(4, 5, 6, True), mk(-6, 5, 7), mk(-1, 8, 9)]
    # position opened at 5 nets -2 -> still a loss: streak = 4
    assert b.account_state(10).loss_streak == 4
    b.trades.append(mk(3, 10, 11))
    assert b.account_state(12).loss_streak == 0


def test_weekly_loss_limit_blocks_entries():
    bull = [AgentResult(n, 60, 1) for n in ["trend", "derivatives", "open_interest", "orderflow", "sentiment"]]
    a = agent({"trade_agent": {"entry": {"mode": "market"}}})
    ok = a.decide(bull, None, MarketContext(90_000.0, 600.0, NOW_MS), AccountState(1000.0))
    assert ok.action == ta.OPEN_LONG and ok.plan.notes["risk_mult"] > 1.0       # strong agreement
    d = a.decide(bull, None, MarketContext(90_000.0, 600.0, NOW_MS), AccountState(1000.0, pnl_week=-70))
    assert d.action == ta.WAIT and "Wekelijks" in d.reason


# ---------------------------------------------------------- limit entries
BULL = [AgentResult(n, 60, 1) for n in ["trend", "derivatives", "open_interest", "orderflow", "sentiment"]]


def test_limit_pullback_plan():
    d = agent().decide(BULL, None, MarketContext(90_000.0, 600.0, NOW_MS), AccountState(1000.0))
    assert d.action == ta.OPEN_LONG and d.plan.entry_type == "limit"
    assert d.plan.entry_price == pytest.approx(90_000 - 0.25 * 600)
    assert d.plan.stop_loss < d.plan.entry_price and d.plan.expires_at == NOW_MS + 45 * 60_000


def test_pending_kept_or_cancelled():
    a = agent()
    pend = plan(entry_price=89_850.0, entry_type="limit", expires_at=NOW_MS + 45 * 60_000)
    acc = AccountState(1000.0, pending=pend)
    assert a.decide(BULL, None, MarketContext(90_000.0, 600.0, NOW_MS), acc).action == ta.WAIT
    d = a.decide(NEUTRAL, None, MarketContext(90_000.0, 600.0, NOW_MS), acc)
    assert d.action == ta.CANCEL_ENTRY
    blocked = MarketContext(90_000.0, 600.0, NOW_MS, entry_block="CPI")
    assert a.decide(BULL, None, blocked, acc).action == ta.CANCEL_ENTRY


def test_paper_limit_fill_then_take_profit_and_expiry():
    b = broker(fee_rate=0.0005, maker_fee_rate=0.0002)
    p = plan(entry_price=89_800.0, stop_loss=88_800.0, take_profit=91_800.0, entry_type="limit",
             expires_at=NOW_MS + 30 * 60_000)
    b.place_entry(p, MarketContext(90_000.0, 600, NOW_MS))
    # first candle does not reach the limit, second does, third hits TP
    out = b.sync(MarketContext(91_900.0, 600, NOW_MS + 15 * 60_000), candles([
        [NOW_MS, 90_000, 90_100, 89_900, 90_000],
        [NOW_MS + 300_000, 90_000, 90_050, 89_700, 89_900],
        [NOW_MS + 600_000, 89_900, 91_900, 89_850, 91_850]]))
    assert b.events[0]["event"] == "entry_filled" and b.events[0]["price"] == 89_800.0
    assert out and out[0].reason == "take_profit" and out[0].entry_price == 89_800.0
    assert out[0].fees == pytest.approx((89_800 + 91_800) * 0.01 * 0.0002)        # both maker

    b2 = broker()
    b2.place_entry(plan(entry_price=89_000.0, entry_type="limit", expires_at=NOW_MS + 30 * 60_000),
                   MarketContext(90_000.0, 600, NOW_MS))
    b2.sync(MarketContext(90_000.0, 600, NOW_MS + 31 * 60_000),
            candles([[NOW_MS, 90_000, 90_100, 89_900, 90_000]]))
    assert b2.pending is None and b2.position is None and b2.events[-1]["event"] == "entry_cancelled"


def test_paper_limit_fill_and_stop_in_same_candle():
    b = broker()
    b.place_entry(plan(entry_price=89_800.0, stop_loss=89_500.0, entry_type="limit"),
                  MarketContext(90_000.0, 600, NOW_MS))
    out = b.sync(MarketContext(89_400.0, 600, NOW_MS + 600_000),
                 candles([[NOW_MS, 90_000, 90_000, 89_400, 89_450]]))
    assert out[0].reason == "stop_loss" and b.position is None


# --------------------------------------------------------- dashboard controls
def test_pause_and_emergency_close(cfg, tmp_path):
    cfg["paths"]["control_dir"] = str(tmp_path / "ctl")
    (tmp_path / "ctl").mkdir()
    eng = Engine(cfg, hub=make_hub(trend=1, fng=15), clock=lambda: NOW_MS)
    (tmp_path / "ctl" / "PAUSE").touch()
    rec = eng.cycle(execute=True)
    assert rec["decision"]["action"] == "WAIT" and "Gepauzeerd" in rec["decision"]["reason"]
    (tmp_path / "ctl" / "PAUSE").unlink()
    rec = eng.cycle(execute=True)
    assert rec["position"] is not None
    (tmp_path / "ctl" / "CLOSE_NOW").touch()
    rec = eng.cycle(execute=True)
    assert rec["executed"]["emergency"] and rec["position"] is None
    assert (tmp_path / "ctl" / "PAUSE").exists() and not (tmp_path / "ctl" / "CLOSE_NOW").exists()


def test_reset_command_sets_balance(tmp_path, monkeypatch):
    import json
    import sys
    from btcbot import __main__ as cli
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text(f"paths:\n  state_file: {tmp_path / 's.json'}\n  journal_file: {tmp_path / 'j.jsonl'}\n")
    (tmp_path / "s.json").write_text(json.dumps({"equity": 512.0, "trades": [], "position": None}))
    monkeypatch.setattr(sys, "argv", ["btcbot", "reset", "-c", str(cfg_file)])
    cli.main()
    st = json.loads((tmp_path / "s.json").read_text())
    assert st["equity"] == 1000.0 and st["starting_equity"] == 1000.0
    assert list(tmp_path.glob("s.*.bak.json"))           # old state kept
