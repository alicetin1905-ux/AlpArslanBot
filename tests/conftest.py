from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from btcbot.config import DEFAULTS, deep_merge
from btcbot.data.hub import DataHub

INTERVAL_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}
NOW_MS = 1_796_256_000_000


class FakeMarket:
    """Mimics BinanceFuturesData with deterministic synthetic data.

    trend: +1 bullish market, -1 bearish market, 0 flat.
    """

    def __init__(self, trend: int = 1, price: float = 90_000.0):
        self.trend = trend
        self.price = price
        self.funding = 0.0001 - 0.0003 * trend          # bull: negative funding (shorts crowded)
        self.global_ls = 1.0 - 0.3 * trend               # bull: retail short
        self.top_ls = self.global_ls + 0.4 * trend       # bull: smart money long
        self.taker_buy_share = 0.5 + 0.1 * trend
        self.book_bias = 0.3 * trend
        self.oi_growth = 0.05                            # OI rising 5% over the window

    def klines(self, symbol, interval, limit=200):
        step = INTERVAL_MS[interval]
        n = limit
        drift = 0.002 * self.trend
        rng = np.random.default_rng(42)
        rets = drift + rng.normal(0, 0.001, n)
        closes = self.price / np.exp(np.cumsum(rets[::-1]))[::-1] * np.exp(rets[-1])
        closes[-1] = self.price
        opens = np.r_[closes[0], closes[:-1]]
        highs = np.maximum(opens, closes) * 1.002
        lows = np.minimum(opens, closes) * 0.998
        vol = np.full(n, 100.0)
        t = NOW_MS - step * np.arange(n)[::-1]
        return pd.DataFrame({
            "open_time": t.astype("int64"), "open": opens, "high": highs, "low": lows,
            "close": closes, "volume": vol, "close_time": (t + step - 1).astype("int64"),
            "quote_volume": vol * closes, "trades": 1000,
            "taker_buy_base": vol * self.taker_buy_share, "taker_buy_quote": vol * closes * 0.5,
        })

    def premium_index(self, symbol):
        return {"mark_price": self.price, "index_price": self.price,
                "funding_rate": self.funding, "next_funding_time": NOW_MS}

    def funding_history(self, symbol, limit=10):
        return [self.funding] * limit

    def open_interest_hist(self, symbol, period="1h", limit=30):
        oi = np.linspace(80_000, 80_000 * (1 + self.oi_growth), limit)
        return pd.DataFrame({"sumOpenInterest": oi, "sumOpenInterestValue": oi * self.price,
                             "timestamp": NOW_MS - INTERVAL_MS[period] * np.arange(limit)[::-1]})

    def _ratio(self, value, period, limit):
        return pd.DataFrame({"longShortRatio": [value] * limit,
                             "timestamp": NOW_MS - INTERVAL_MS[period] * np.arange(limit)[::-1]})

    def global_long_short_ratio(self, symbol, period="1h", limit=30):
        return self._ratio(self.global_ls, period, limit)

    def top_trader_position_ratio(self, symbol, period="1h", limit=30):
        return self._ratio(self.top_ls, period, limit)

    def depth(self, symbol, limit=500):
        bid_q, ask_q = 10 * (1 + self.book_bias), 10 * (1 - self.book_bias)
        bids = [(self.price - 1 - i * 5, bid_q) for i in range(50)]
        asks = [(self.price + 1 + i * 5, ask_q) for i in range(50)]
        return {"bids": bids, "asks": asks}

    def last_price(self, symbol):
        return self.price


class FakeSentiment:
    def __init__(self, value: int = 20):
        self.value = value

    def fear_greed(self, limit=8):
        return [self.value] + [50] * (limit - 1)


def make_hub(trend=1, fng=20) -> DataHub:
    return DataHub(market=FakeMarket(trend), sentiment=FakeSentiment(fng))


# "classic" behaviour: market entry, fixed SL/TP, flat sizing. Tests of the base rules use this;
# the newer exit/entry/sizing features have their own tests (test_execution.py).
CLASSIC = {
    "trade_agent": {"entry": {"mode": "market"}},
    "risk": {"partial_tp": {"enabled": False}, "trailing_stop": {"enabled": False},
             "time_stop": {"enabled": False},
             "sizing": {"conviction": {"enabled": False}, "loss_streak": {"after": 0}}},
}
CLASSIC_CFG = deep_merge(DEFAULTS, CLASSIC)


@pytest.fixture
def cfg(tmp_path):
    # coinbase_premium / options need their own sources: they have dedicated tests
    return deep_merge(CLASSIC_CFG, {
        "paths": {"state_file": str(tmp_path / "state.json"),
                  "journal_file": str(tmp_path / "journal.jsonl")},
        "decide_on_candle_close": None,
        "agents": {"coinbase_premium": {"enabled": False}, "options": {"enabled": False}},
    })
