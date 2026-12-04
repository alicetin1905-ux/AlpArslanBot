"""Order flow of the live broker against a mocked ccxt exchange (no network)."""
from unittest.mock import MagicMock

from btcbot.brokers.base import StateStore
from btcbot.brokers.binance_live import BinanceLiveBroker
from btcbot.trader.models import MarketContext, TradePlan

from .conftest import NOW_MS

SYM = "BTC/USDT:USDT"
PLAN = TradePlan("long", 0.01, 90_000.0, 89_000.0, 92_000.0, 2, 10.0)


def make(tmp_path, positions=None):
    b = BinanceLiveBroker.__new__(BinanceLiveBroker)
    super(BinanceLiveBroker, b).__init__(StateStore(tmp_path / "live.json"))
    b.ex = MagicMock()
    b.ex.amount_to_precision.side_effect = lambda s, q: str(q)
    b.ex.create_order.return_value = {"id": "1", "average": 90_010.0}
    b.ex.fetch_positions.return_value = positions or []
    b.market_symbol, b.margin_mode, b.fee_rate = SYM, "isolated", 0.0005
    b.events = []
    return b


def test_open_places_entry_sl_and_tp(tmp_path):
    b = make(tmp_path)
    pos = b.open(PLAN, MarketContext(90_000.0, 600, NOW_MS))
    calls = b.ex.create_order.call_args_list
    assert calls[0].args[:4] == (SYM, "market", "buy", 0.01)
    assert calls[1].args[5]["stopLossPrice"] == 89_000.0 and calls[1].args[5]["reduceOnly"]
    assert calls[2].args[5]["takeProfitPrice"] == 92_000.0 and calls[2].args[2] == "sell"
    b.ex.set_leverage.assert_called_once_with(2, SYM)
    assert pos.entry_price == 90_010.0


def test_open_closes_if_protection_fails(tmp_path):
    b = make(tmp_path)
    b.ex.create_order.side_effect = [{"id": "1", "average": 90_000.0}, RuntimeError("rejected"),
                                     {"id": "3"}]
    try:
        b.open(PLAN, MarketContext(90_000.0, 600, NOW_MS))
        raise AssertionError("expected failure")
    except RuntimeError:
        pass
    last = b.ex.create_order.call_args_list[-1]
    assert last.args[2] == "sell" and last.args[5] == {"reduceOnly": True}
    assert b.position is None


def test_sync_detects_exchange_close_and_cancels_algo_orders(tmp_path):
    b = make(tmp_path)
    b.open(PLAN, MarketContext(90_000.0, 600, NOW_MS))
    b.ex.fetch_positions.return_value = []  # SL/TP was hit on the exchange
    b.ex.fetch_my_trades.return_value = [{"side": "buy", "price": 90_010, "amount": 0.01},
                                        {"side": "sell", "price": 92_000, "amount": 0.01}]
    closed = b.sync(MarketContext(92_050.0, 600, NOW_MS + 60_000), None)
    assert closed[0].reason.startswith("take_profit") and closed[0].exit_price == 92_000
    cancel_params = [c.args[1] for c in b.ex.cancel_all_orders.call_args_list]
    assert {"trigger": True} in cancel_params and {} in cancel_params
    assert b.position is None


# ------------------------------------------------ partial TP and limit entries
PARTIAL = TradePlan("long", 0.02, 90_000.0, 89_000.0, 94_000.0, 2, 20.0, partial_tp=91_000.0, partial_qty=0.01)


def test_open_with_partial_places_two_take_profits(tmp_path):
    b = make(tmp_path)
    b.open(PARTIAL, MarketContext(90_000.0, 600, NOW_MS))
    calls = b.ex.create_order.call_args_list
    assert calls[1].args[3] == 0.02 and calls[1].args[5]["stopLossPrice"] == 89_000.0
    assert calls[2].args[3] == 0.01 and calls[2].args[5]["takeProfitPrice"] == 91_000.0
    assert calls[3].args[3] == 0.01 and calls[3].args[5]["takeProfitPrice"] == 94_000.0
    assert b.position.partial_tp == 91_000.0 and b.position.initial_qty == 0.02


def test_sync_detects_partial_then_final_close(tmp_path):
    b = make(tmp_path)
    b.open(PARTIAL, MarketContext(90_000.0, 600, NOW_MS))
    b.ex.fetch_positions.return_value = [{"contracts": 0.01}]
    out = b.sync(MarketContext(91_050.0, 600, NOW_MS + 60_000), None)
    assert out[0].partial and out[0].qty == 0.01 and b.position.qty == 0.01
    b.ex.fetch_positions.return_value = []
    b.ex.fetch_my_trades.return_value = [{"side": "sell", "price": 91_000, "amount": 0.01},
                                        {"side": "sell", "price": 90_010, "amount": 0.01}]
    out = b.sync(MarketContext(90_000.0, 600, NOW_MS + 120_000), None)
    assert out[0].exit_price == 90_010 and not out[0].partial and b.position is None


def test_limit_entry_is_post_only_and_protected_on_fill(tmp_path):
    b = make(tmp_path)
    b.ex.price_to_precision.side_effect = lambda s, p: str(p)
    plan = TradePlan("long", 0.01, 89_850.0, 88_900.0, 91_750.0, 2, 10.0, entry_type="limit",
                     expires_at=NOW_MS + 45 * 60_000)
    b.place_entry(plan, MarketContext(90_000.0, 600, NOW_MS))
    first = b.ex.create_order.call_args_list[0]
    assert first.args[1:5] == ("limit", "buy", 0.01, 89_850.0) and first.args[5] == {"postOnly": True}
    assert b.pending and b.position is None
    # still resting
    b.ex.fetch_order.return_value = {"status": "open"}
    b.sync(MarketContext(90_000.0, 600, NOW_MS + 60_000), None)
    assert b.pending is not None
    # filled -> SL and TP placed
    b.ex.fetch_positions.return_value = [{"contracts": 0.01, "entryPrice": 89_850.0}]
    b.sync(MarketContext(89_900.0, 600, NOW_MS + 120_000), None)
    assert b.pending is None and b.position.entry_price == 89_850.0
    kinds = [c.args[5] for c in b.ex.create_order.call_args_list[1:]]
    assert any("stopLossPrice" in k for k in kinds) and any("takeProfitPrice" in k for k in kinds)
    assert b.events[-1]["event"] == "entry_filled"


def test_limit_entry_expires_and_is_cancelled(tmp_path):
    b = make(tmp_path)
    b.ex.price_to_precision.side_effect = lambda s, p: str(p)
    plan = TradePlan("long", 0.01, 89_850.0, 88_900.0, 91_750.0, 2, 10.0, entry_type="limit",
                     expires_at=NOW_MS + 45 * 60_000)
    b.place_entry(plan, MarketContext(90_000.0, 600, NOW_MS))
    b.sync(MarketContext(90_500.0, 600, NOW_MS + 46 * 60_000), None)
    b.ex.cancel_order.assert_called_with("1", SYM)
    assert b.pending is None and b.position is None


def test_post_only_rejection_clears_pending(tmp_path):
    b = make(tmp_path)
    b.ex.price_to_precision.side_effect = lambda s, p: str(p)
    b.place_entry(TradePlan("long", 0.01, 89_850.0, 88_900.0, 91_750.0, 2, 10.0, entry_type="limit"),
                  MarketContext(90_000.0, 600, NOW_MS))
    b.ex.fetch_order.return_value = {"status": "expired"}
    b.sync(MarketContext(90_000.0, 600, NOW_MS + 60_000), None)
    assert b.pending is None
