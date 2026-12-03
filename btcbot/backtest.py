"""Backtest: replay Binance history through the real agents, Trade agent and paper broker.

At every step the simulated clock moves forward and every data source only
returns what was known at that moment (closed candles, past funding, past OI),
so there is no look-ahead.

What has no history is left out of a backtest (and reported as such):
order book depth, news headlines, Deribit options, OKX/Bybit data, realized
liquidations and the macro calendar. Binance keeps open interest and
long/short ratios for the last 30 days only, which limits the window.
"""
from __future__ import annotations

import copy
import logging
import math
import tempfile
import time
from pathlib import Path
from typing import Callable

import pandas as pd
import requests

from .data.binance import KLINE_COLUMNS
from .timeutil import interval_ms

log = logging.getLogger(__name__)

DAY_MS = 86_400_000


class _Clock:
    def __init__(self, t: int = 0):
        self.t = t

    def __call__(self) -> int:
        return self.t


# --------------------------------------------------------------------- download
class _Downloader:
    def __init__(self, base_url: str, timeout: float = 15, pause: float = 0.15,
                 session: requests.Session | None = None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.pause = pause
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = "Mozilla/5.0 (compatible; btcbot/0.1)"

    def get(self, path: str, params: dict):
        for attempt in range(4):
            resp = self.session.get(self.base_url + path, params=params, timeout=self.timeout)
            if resp.status_code == 451:
                raise RuntimeError("Binance blokkeert deze locatie (HTTP 451)")
            if resp.status_code in (418, 429):
                time.sleep(2 ** attempt * 5)
                continue
            resp.raise_for_status()
            time.sleep(self.pause)
            return resp.json()
        raise RuntimeError(f"rate limit bij {path}")

    def backward(self, path: str, params: dict, start: int, end: int, limit: int,
                 ts_of: Callable[[object], int]) -> list:
        """Page backwards from `end` to `start` using endTime (works for all Binance endpoints)."""
        rows: list = []
        cursor = end
        while cursor > start:
            batch = self.get(path, {**params, "endTime": cursor, "limit": limit})
            if not batch:
                break
            rows.extend(batch)
            oldest = min(ts_of(r) for r in batch)
            if oldest >= cursor or len(batch) < 2:
                break
            cursor = oldest - 1
        rows = [r for r in rows if start <= ts_of(r) <= end]
        uniq = {ts_of(r): r for r in rows}
        return [uniq[k] for k in sorted(uniq)]


def _kline_frame(raw: list) -> pd.DataFrame:
    df = pd.DataFrame(raw, columns=KLINE_COLUMNS)
    for col in ("open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base", "taker_buy_quote"):
        df[col] = df[col].astype(float)
    df["open_time"] = df["open_time"].astype("int64")
    df["close_time"] = df["close_time"].astype("int64")
    return df.drop(columns=["ignore"]).reset_index(drop=True)


# --------------------------------------------------------------- replay sources
def _closed_tail(df: pd.DataFrame, now: int, limit: int, time_col: str = "close_time") -> pd.DataFrame:
    idx = int(df[time_col].searchsorted(now, side="left"))   # rows with time < now
    return df.iloc[max(0, idx - limit):idx].reset_index(drop=True)


class HistoricalMarket:
    """Drop-in replacement for BinanceFuturesData that serves history up to clock()."""

    def __init__(self, clock: Callable[[], int], klines: dict[str, pd.DataFrame], funding: pd.DataFrame,
                 premium: pd.DataFrame | None, oi: dict[str, pd.DataFrame],
                 global_ls: pd.DataFrame, top_ls: pd.DataFrame):
        self.clock = clock
        self._klines = {k: v.sort_values("open_time").reset_index(drop=True) for k, v in klines.items()}
        self._funding = funding.sort_values("fundingTime").reset_index(drop=True)
        self._premium = premium
        self._oi = {k: v.sort_values("timestamp").reset_index(drop=True) for k, v in oi.items()}
        self._gls = global_ls.sort_values("timestamp").reset_index(drop=True)
        self._tls = top_ls.sort_values("timestamp").reset_index(drop=True)
        self._finest = min(self._klines, key=interval_ms)

    def klines(self, symbol: str, interval: str, limit: int = 200) -> pd.DataFrame:
        if interval not in self._klines:
            raise RuntimeError(f"geen historie voor interval {interval}")
        return _closed_tail(self._klines[interval], self.clock(), limit)

    def last_price(self, symbol: str) -> float:
        df = _closed_tail(self._klines[self._finest], self.clock(), 1)
        if df.empty:
            raise RuntimeError("geen prijs beschikbaar")
        return float(df["close"].iloc[-1])

    def premium_index(self, symbol: str) -> dict:
        price = self.last_price(symbol)
        past = self._funding[self._funding["fundingTime"] < self.clock()]
        rate = float(past["fundingRate"].iloc[-1]) if len(past) else 0.0001
        return {"mark_price": price, "index_price": price, "funding_rate": rate, "next_funding_time": 0}

    def funding_history(self, symbol: str, limit: int = 10) -> list[float]:
        past = self._funding[self._funding["fundingTime"] < self.clock()]
        return past["fundingRate"].astype(float).tail(limit).tolist()

    def premium_klines(self, symbol: str, interval: str = "1h", limit: int = 168) -> pd.DataFrame:
        if self._premium is None:
            raise RuntimeError("geen premium-historie")
        return _closed_tail(self._premium, self.clock(), limit)

    def open_interest_hist(self, symbol: str, period: str = "1h", limit: int = 30) -> pd.DataFrame:
        if period not in self._oi:
            raise RuntimeError(f"geen OI-historie voor {period}")
        df = self._oi[period]
        # a statistics row with timestamp T covers the period ending at T + period
        return _closed_tail(df.assign(_end=df["timestamp"] + interval_ms(period)), self.clock(), limit,
                            "_end").drop(columns=["_end"])

    def global_long_short_ratio(self, symbol: str, period: str = "1h", limit: int = 30) -> pd.DataFrame:
        return _closed_tail(self._gls, self.clock(), limit, "timestamp")

    def top_trader_position_ratio(self, symbol: str, period: str = "1h", limit: int = 30) -> pd.DataFrame:
        return _closed_tail(self._tls, self.clock(), limit, "timestamp")

    def depth(self, symbol: str, limit: int = 500) -> dict:
        raise RuntimeError("geen orderboek-historie in backtest")


class HistoricalSpot:
    def __init__(self, clock: Callable[[], int], klines: dict[str, pd.DataFrame]):
        self.clock = clock
        self._klines = klines

    def klines(self, interval: str, limit: int = 500) -> pd.DataFrame:
        return _closed_tail(self._klines[interval], self.clock(), limit)


class HistoricalCoinbase:
    def __init__(self, clock: Callable[[], int], candles: pd.DataFrame, interval: str):
        self.clock = clock
        self._df = candles.assign(close_time=candles["open_time"] + interval_ms(interval) - 1)
        self.interval = interval

    def candles(self, interval: str = "15m") -> pd.DataFrame:
        return _closed_tail(self._df, self.clock(), 300).drop(columns=["close_time"])


class HistoricalFearGreed:
    def __init__(self, clock: Callable[[], int], values: pd.DataFrame):
        self.clock = clock
        self._df = values.sort_values("timestamp").reset_index(drop=True)   # timestamp ms, value

    def fear_greed(self, limit: int = 8) -> list[int]:
        past = self._df[self._df["timestamp"] <= self.clock()]
        return past["value"].astype(int).tail(limit).tolist()[::-1]   # newest first


# ------------------------------------------------------------------- download all
def needed_intervals(cfg: dict) -> dict[str, int]:
    """interval -> number of bars of warm-up history the agents need."""
    a = cfg["agents"]
    need: dict[str, int] = {}

    def add(interval, bars):
        need[interval] = max(need.get(interval, 0), int(bars) + 5)

    if a["trend"].get("enabled", True):
        for tf in a["trend"]["timeframes"]:
            add(tf, 301)
    if a["open_interest"].get("enabled", True):
        add(a["open_interest"]["period"], a["open_interest"].get("history", 500) + 1)
    if a["orderflow"].get("enabled", True):
        add(a["orderflow"]["interval"], a["orderflow"].get("history", 600) + 1)
    if a["liquidations"].get("enabled", True):
        add(a["liquidations"]["period"], a["liquidations"].get("bars", 500))
    if a.get("coinbase_premium", {}).get("enabled", True):
        add(a["coinbase_premium"].get("interval", "15m"), 305)
    add(cfg["risk"]["atr_timeframe"], 250)
    add(cfg.get("sync_interval", "5m"), 200)
    return need


def download_history(cfg: dict, start: int, end: int, clock: _Clock, progress=print):
    """Download everything the backtest needs and return replay sources."""
    sym = cfg["symbol"]
    fut = _Downloader(cfg["binance"]["base_url"])
    need = needed_intervals(cfg)
    oi_floor = int(time.time() * 1000) - 30 * DAY_MS + 3_600_000   # Binance: last 30 days only

    klines = {}
    for interval, bars in need.items():
        s = start - bars * interval_ms(interval)
        progress(f"  futures candles {interval} ...")
        raw = fut.backward("/fapi/v1/klines", {"symbol": sym, "interval": interval}, s, end, 1500,
                           lambda r: int(r[0]))
        klines[interval] = _kline_frame(raw)

    progress("  funding ...")
    fr = fut.backward("/fapi/v1/fundingRate", {"symbol": sym}, start - 40 * DAY_MS, end, 1000,
                      lambda r: int(r["fundingTime"]))
    funding = pd.DataFrame(fr)
    funding["fundingRate"] = funding["fundingRate"].astype(float)
    funding["fundingTime"] = funding["fundingTime"].astype("int64")

    progress("  premium index ...")
    pr = fut.backward("/fapi/v1/premiumIndexKlines", {"symbol": sym, "interval": "1h"},
                      start - 8 * DAY_MS, end, 1500, lambda r: int(r[0]))
    premium = _kline_frame(pr)

    def stats(path, period):
        rows = fut.backward(path, {"symbol": sym, "period": period}, max(oi_floor, start - 30 * DAY_MS),
                            end, 500, lambda r: int(r["timestamp"]))
        df = pd.DataFrame(rows)
        for col in df.columns:
            if col not in ("symbol", "timestamp"):
                df[col] = df[col].astype(float)
        df["timestamp"] = df["timestamp"].astype("int64")
        return df

    a = cfg["agents"]
    oi = {}
    for period in {a["open_interest"]["period"], a["liquidations"]["period"]}:
        progress(f"  open interest {period} ...")
        oi[period] = stats("/futures/data/openInterestHist", period)
    progress("  long/short ratio's ...")
    period = a["derivatives"].get("period", "1h")
    gls = stats("/futures/data/globalLongShortAccountRatio", period)
    tls = stats("/futures/data/topLongShortPositionRatio", period)

    market = HistoricalMarket(clock, klines, funding, premium, oi, gls, tls)

    spot = None
    if (cfg.get("sources", {}).get("binance_spot") or {}).get("enabled", True):
        sp = _Downloader((cfg.get("sources", {}).get("binance_spot") or {}).get(
            "base_url", "https://data-api.binance.vision"))
        sk = {}
        for interval in {a["orderflow"]["interval"], a.get("coinbase_premium", {}).get("interval", "15m")}:
            bars = need.get(interval, 600)
            progress(f"  spot candles {interval} ...")
            raw = sp.backward("/api/v3/klines", {"symbol": sym, "interval": interval},
                              start - bars * interval_ms(interval), end, 1000, lambda r: int(r[0]))
            sk[interval] = _kline_frame(raw)
        spot = HistoricalSpot(clock, sk)

    coinbase = None
    if (cfg.get("sources", {}).get("coinbase") or {}).get("enabled", True) and \
            a.get("coinbase_premium", {}).get("enabled", True):
        progress("  coinbase candles ...")
        coinbase = _download_coinbase(a["coinbase_premium"].get("interval", "15m"),
                                      start - 305 * interval_ms("15m"), end, clock)

    progress("  fear & greed ...")
    fg = requests.get("https://api.alternative.me/fng/", params={"limit": 0}, timeout=15).json()["data"]
    fng = HistoricalFearGreed(clock, pd.DataFrame(
        {"timestamp": [int(d["timestamp"]) * 1000 for d in fg], "value": [int(d["value"]) for d in fg]}))
    return market, spot, coinbase, fng


def _download_coinbase(interval: str, start: int, end: int, clock: _Clock) -> HistoricalCoinbase | None:
    from datetime import datetime, timezone
    gran = {"5m": 300, "15m": 900, "1h": 3600}[interval]
    sess = requests.Session()
    sess.headers["User-Agent"] = "Mozilla/5.0 (compatible; btcbot/0.1)"
    rows, cursor = [], start
    step = 300 * gran * 1000
    try:
        while cursor < end:
            s = datetime.fromtimestamp(cursor / 1000, tz=timezone.utc).isoformat()
            e = datetime.fromtimestamp(min(end, cursor + step) / 1000, tz=timezone.utc).isoformat()
            r = sess.get("https://api.exchange.coinbase.com/products/BTC-USD/candles",
                         params={"granularity": gran, "start": s, "end": e}, timeout=15)
            r.raise_for_status()
            rows.extend(r.json())
            cursor += step
            time.sleep(0.2)
    except Exception as exc:
        log.warning("Coinbase-historie mislukt: %s", exc)
        return None
    df = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"]).drop_duplicates("time")
    df["open_time"] = df["time"].astype("int64") * 1000
    return HistoricalCoinbase(clock, df.drop(columns=["time"]).sort_values("open_time").reset_index(drop=True),
                              interval)


# ------------------------------------------------------------------------- run
def backtest_config(cfg: dict, out_dir: Path) -> dict:
    """Copy of cfg adapted for a backtest (paper, no live-only sources, own files)."""
    c = copy.deepcopy(cfg)
    c["mode"] = "paper"
    c["parallel_agents"] = False
    c["sync_interval"] = c.get("backtest", {}).get("sync_interval", "5m")
    c["decide_on_candle_close"] = c.get("decide_on_candle_close") or c.get("backtest", {}).get("step", "15m")
    c["paths"] = {"state_file": str(out_dir / "state.json"), "journal_file": str(out_dir / "journal.jsonl")}
    c["macro"] = {**c.get("macro", {}), "enabled": False}
    news = c["agents"]["sentiment"].setdefault("news", {})
    news["enabled"] = False
    news.setdefault("llm", {})["enabled"] = False
    c["agents"]["options"] = {**c["agents"].get("options", {}), "enabled": False}
    oi = c["agents"]["open_interest"]
    oi["history"] = min(int(oi.get("history", 500)), int(c.get("backtest", {}).get("oi_history", 168)))
    return c


def run_backtest(cfg: dict, days: float = 21, step: str = "15m", end_ms: int | None = None,
                 out_dir: str | Path | None = None, sources=None, progress=print) -> dict:
    from .agents import build_agents
    from .brokers.base import StateStore
    from .brokers.paper import PaperBroker
    from .data.hub import DataHub
    from .engine import Engine

    out = Path(out_dir or tempfile.mkdtemp(prefix="backtest_"))
    out.mkdir(parents=True, exist_ok=True)
    c = backtest_config(cfg, out)
    for f in ("state.json", "journal.jsonl"):
        (out / f).unlink(missing_ok=True)

    step_ms = interval_ms(step)
    end = end_ms or (int(time.time() * 1000) // step_ms) * step_ms
    start = end - int(days * DAY_MS)
    clock = _Clock(start)

    if sources is None:
        progress(f"Historie downloaden ({days:g} dagen + opwarmperiode) ...")
        sources = download_history(c, start, end, clock, progress)
    market, spot, coinbase, fng = sources
    for s in (market, spot, coinbase, fng):
        if s is not None:
            s.clock = clock

    hub = DataHub(market=market, sentiment=fng, news=None, spot=spot, exchanges=[], coinbase=coinbase,
                  options=None, clock=clock)
    if coinbase is None:
        c["agents"].setdefault("coinbase_premium", {})["enabled"] = False
    risk = c["risk"]
    broker = PaperBroker(StateStore(out / "state.json"), risk["paper_starting_equity"], risk["fee_rate"],
                         risk["slippage_bps"])
    engine = Engine(c, hub=hub, broker=broker, agents=build_agents(hub, c), clock=clock)

    equity_curve = []
    t = start
    n_steps = int((end - start) // step_ms)
    for i in range(n_steps + 1):
        clock.t = t
        try:
            rec = engine.cycle(execute=True)
            equity_curve.append((t, rec["equity"], rec["price"]))
        except Exception as exc:
            log.debug("stap %s mislukt: %s", t, exc)
        if progress and i % max(1, n_steps // 10) == 0:
            progress(f"  {i / max(n_steps, 1) * 100:3.0f}%  equity {broker.equity():,.2f}")
        t += step_ms

    if broker.position:   # close at the end so results are comparable
        from .trader.models import MarketContext
        broker.close(MarketContext(market.last_price(c["symbol"]), 0, end), "einde backtest")

    report = summarize(broker, equity_curve, float(risk["paper_starting_equity"]))
    report.update({"days": days, "step": step, "out_dir": str(out),
                   "journal": str(out / "journal.jsonl"),
                   "not_in_backtest": ["orderboek", "nieuws", "Deribit opties", "OKX/Bybit",
                                       "gerealiseerde liquidaties", "macro-kalender"]})
    return report


def summarize(broker, equity_curve: list, start_equity: float) -> dict:
    trades = broker.trades
    pnls = [t.pnl for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    eq = pd.Series([e for _, e, _ in equity_curve]) if equity_curve else pd.Series([start_equity])
    peak = eq.cummax()
    max_dd = float(((eq - peak) / peak).min() * 100) if len(eq) else 0.0
    if equity_curve:
        daily = pd.Series([e for _, e, _ in equity_curve],
                          index=pd.to_datetime([ts for ts, _, _ in equity_curve], unit="ms")).resample("1D").last()
        rets = daily.pct_change().dropna()
        sharpe = float(rets.mean() / rets.std() * math.sqrt(365)) if len(rets) > 2 and rets.std() > 0 else None
        bh = (equity_curve[-1][2] / equity_curve[0][2] - 1) * 100
    else:
        sharpe, bh = None, 0.0
    end_equity = broker.equity()
    return {
        "start_equity": start_equity,
        "end_equity": round(end_equity, 2),
        "return_pct": round((end_equity / start_equity - 1) * 100, 2),
        "buy_and_hold_pct": round(bh, 2),
        "trades": len(trades),
        "winrate_pct": round(len(wins) / len(trades) * 100, 1) if trades else 0.0,
        "profit_factor": round(sum(wins) / -sum(losses), 2) if losses and sum(losses) < 0 else None,
        "avg_win": round(sum(wins) / len(wins), 2) if wins else 0.0,
        "avg_loss": round(sum(losses) / len(losses), 2) if losses else 0.0,
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe": None if sharpe is None else round(sharpe, 2),
        "fees": round(sum(t.fees for t in trades), 2),
        "exit_reasons": pd.Series([t.reason.split(" ")[0] for t in trades]).value_counts().to_dict() if trades else {},
    }
