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
