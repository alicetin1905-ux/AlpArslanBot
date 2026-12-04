"""Backtest replay on synthetic history (no network)."""
import numpy as np
import pandas as pd

from btcbot.backtest import (HistoricalCoinbase, HistoricalFearGreed, HistoricalMarket, HistoricalSpot,
                             _Clock, needed_intervals, run_backtest)
from btcbot.config import DEFAULTS, deep_merge
from btcbot.timeutil import interval_ms

DAY = 86_400_000
END = 1_796_256_000_000          # multiple of 15m
DAYS = 2


def _base_5m(n_days: float, seed: int = 7) -> pd.DataFrame:
    n = int(n_days * 288)
    rng = np.random.default_rng(seed)
    # alternating up/down legs so both long and short setups can occur
    drift = 0.0006 * np.sign(np.sin(np.arange(n) / 400))
    close = 80_000 * np.exp(np.cumsum(drift + rng.normal(0, 0.0015, n)))
    open_ = np.r_[close[0], close[:-1]]
    t = END - 300_000 * np.arange(n)[::-1]
    vol = rng.uniform(50, 150, n)
    return pd.DataFrame({
        "open_time": t.astype("int64"), "open": open_, "close": close,
        "high": np.maximum(open_, close) * (1 + rng.uniform(0, 0.001, n)),
        "low": np.minimum(open_, close) * (1 - rng.uniform(0, 0.001, n)),
        "volume": vol, "taker_buy_base": vol * (0.5 + 2 * drift + rng.normal(0, 0.03, n)),
    })


def _resample(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    step = interval_ms(interval)
    g = df.groupby(df["open_time"] // step * step)
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                        "close": g["close"].last(), "volume": g["volume"].sum(),
                        "taker_buy_base": g["taker_buy_base"].sum()})
    out.index.name = "open_time"
    out = out.reset_index()
    out["close_time"] = out["open_time"] + step - 1
    out["quote_volume"] = out["volume"] * out["close"]
    out["taker_buy_quote"] = out["taker_buy_base"] * out["close"]
    out["trades"] = 1000
    return out


def synthetic_sources(cfg: dict, clock: _Clock):
    need = needed_intervals(cfg)
    warm = max(bars * interval_ms(iv) for iv, bars in need.items()) / DAY + 1
    base = _base_5m(DAYS + warm)
    klines = {iv: _resample(base, iv) for iv in set(need) | {"5m", "15m"}}
    h1 = klines["1h"]
    rng = np.random.default_rng(3)
    oi = {}
    for period in ("1h", "5m"):
        k = klines[period]
        level = 80_000 * np.exp(np.cumsum(rng.normal(0, 0.002, len(k))))
        oi[period] = pd.DataFrame({"timestamp": k["open_time"], "sumOpenInterest": level,
                                   "sumOpenInterestValue": level * k["close"]})
    f_times = h1["open_time"][h1["open_time"] % (8 * 3_600_000) == 0]
    funding = pd.DataFrame({"fundingTime": f_times, "fundingRate": rng.normal(0.0001, 0.00008, len(f_times))})
    premium = h1.assign(close=rng.normal(0.0002, 0.0003, len(h1)))
    ratio = lambda v: pd.DataFrame({"timestamp": h1["open_time"],                     # noqa: E731
                                    "longShortRatio": v + rng.normal(0, 0.05, len(h1))})
    market = HistoricalMarket(clock, klines, funding, premium, oi, ratio(1.2), ratio(1.0))
    spot = HistoricalSpot(clock, {iv: klines[iv] for iv in ("5m", "15m")})
    cb = klines["15m"][["open_time", "low", "high", "open", "close", "volume"]].copy()
    cb["close"] *= 1 + rng.normal(0, 0.0005, len(cb))
    coinbase = HistoricalCoinbase(clock, cb, "15m")
    days = np.arange(END - 90 * DAY, END, DAY)
    fng = HistoricalFearGreed(clock, pd.DataFrame({"timestamp": days, "value": rng.integers(10, 90, len(days))}))
    return market, spot, coinbase, fng


def test_historical_market_has_no_lookahead():
    clock = _Clock(END - DAY)
    market, spot, coinbase, fng = synthetic_sources(DEFAULTS, clock)
    for iv in ("5m", "1h", "4h"):
        df = market.klines("BTCUSDT", iv, 50)
        assert len(df) == 50 and df["close_time"].max() < clock.t
    assert market.open_interest_hist("BTCUSDT", "1h", 10)["timestamp"].max() + 3_600_000 <= clock.t
    assert len(market.funding_history("BTCUSDT", 5)) == 5
    assert coinbase.candles("15m")["open_time"].max() + 900_000 <= clock.t
    clock.t += 3_600_000
    assert market.klines("BTCUSDT", "1h", 1)["close_time"].iloc[-1] < clock.t
    assert fng.fear_greed(3)


def test_backtest_runs_on_synthetic_history(tmp_path):
    cfg = deep_merge(DEFAULTS, {"agents": {"trend": {"timeframes": {"15m": 0.3, "1h": 0.7}}}})
    clock = _Clock(END - DAYS * DAY)
    sources = synthetic_sources(cfg, clock)
    report = run_backtest(cfg, days=DAYS, step="15m", end_ms=END, out_dir=tmp_path, sources=sources,
                          progress=None)
    assert report["days"] == DAYS
    assert report["start_equity"] == 1000.0
    for key in ("return_pct", "trades", "winrate_pct", "max_drawdown_pct", "buy_and_hold_pct"):
        assert key in report
    assert report["max_drawdown_pct"] <= 0
    lines = (tmp_path / "journal.jsonl").read_text().splitlines()
    assert len(lines) >= DAYS * 96            # one decision per 15m step
    import json
    rec = json.loads(lines[-1])
    agents = {a["name"]: a for a in rec["agents"]}
    for name in ("trend", "derivatives", "open_interest", "orderflow", "liquidations", "coinbase_premium"):
        assert agents[name]["ok"], (name, agents[name]["error"])
    assert "options" not in agents            # no history -> disabled in backtests


def test_exit_kind_groups_reasons():
    from btcbot.backtest import exit_kind
    assert exit_kind("3 agents wijzen tegen de positie in") == "tegenstemmen"
    assert exit_kind("Gewogen score -31.0 tegen de positie") == "score_tegen"
    assert exit_kind("Tijdstop: 24 uur open en pas +0.1R") == "tijdstop"
    assert exit_kind("stop_loss") == "stop_loss" and exit_kind("take_profit") == "take_profit"
