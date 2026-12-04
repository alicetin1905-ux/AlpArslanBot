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
import json
import logging
import math
import pickle
import tempfile
import time
from dataclasses import dataclass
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


class HistoricalExchange:
    """Recorded OKX/Bybit data (see recorder.py) replayed like OkxPerp / BybitPerp."""

    def __init__(self, name: str, clock: Callable[[], int], oi: pd.DataFrame | None,
                 liquidations: pd.DataFrame | None = None):
        self.name = name
        self.clock = clock
        self._oi = oi.sort_values("timestamp").reset_index(drop=True) if oi is not None else None
        self._liq = liquidations.sort_values("ts").reset_index(drop=True) if liquidations is not None else None

    def open_interest_hist(self, period: str = "1h", limit: int = 100) -> pd.DataFrame:
        if self._oi is None or period != "1h":
            raise RuntimeError(f"geen opgenomen OI voor {self.name} {period}")
        df = self._oi.assign(_end=self._oi["timestamp"] + interval_ms(period))
        return _closed_tail(df, self.clock(), limit, "_end")[["timestamp", "oi"]]

    def liquidations(self, since_ms: int, max_pages: int = 5) -> list[dict]:
        if self._liq is None:
            raise RuntimeError(f"geen opgenomen liquidaties voor {self.name}")
        now = self.clock()
        d = self._liq[(self._liq["ts"] >= since_ms) & (self._liq["ts"] < now)]
        return d[["ts", "side", "btc", "price"]].to_dict("records")


def recorded_exchanges(cfg: dict, clock: Callable[[], int], start: int) -> list[HistoricalExchange]:
    """Recorded exchange data, only when it covers the whole backtest (else results would shift mid-way)."""
    from .recorder import load_series
    out = []
    okx_oi, okx_liq = load_series(cfg, "okx_oi_1h"), load_series(cfg, "okx_liquidations")
    covered = lambda df, col: df is not None and int(df[col].min()) <= start   # noqa: E731
    if covered(okx_oi, "timestamp") or covered(okx_liq, "ts"):
        out.append(HistoricalExchange("okx", clock, okx_oi if covered(okx_oi, "timestamp") else None,
                                      okx_liq if covered(okx_liq, "ts") else None))
    by_oi = load_series(cfg, "bybit_oi_1h")
    if covered(by_oi, "timestamp"):
        out.append(HistoricalExchange("bybit", clock, by_oi))
    return out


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

    from .recorder import load_series

    def stats(path, period, recorded_name):
        rows = fut.backward(path, {"symbol": sym, "period": period}, max(oi_floor, start - 30 * DAY_MS),
                            end, 500, lambda r: int(r["timestamp"]))
        df = pd.DataFrame(rows)
        for col in df.columns:
            if col not in ("symbol", "timestamp"):
                df[col] = df[col].astype(float)
        df = df.drop(columns=[c for c in ("symbol",) if c in df.columns])
        rec = load_series(cfg, recorded_name)        # own archive: goes back further than 30 days
        if rec is not None:
            rec = rec[[c for c in df.columns if c in rec.columns]]
            df = pd.concat([rec, df], ignore_index=True).drop_duplicates("timestamp", keep="last")
        df["timestamp"] = df["timestamp"].astype("int64")
        return df.sort_values("timestamp").reset_index(drop=True)

    a = cfg["agents"]
    oi = {}
    for period in {a["open_interest"]["period"], a["liquidations"]["period"]}:
        progress(f"  open interest {period} ...")
        oi[period] = stats("/futures/data/openInterestHist", period, f"oi_{period}")
    progress("  long/short ratio's ...")
    period = a["derivatives"].get("period", "1h")
    gls = stats("/futures/data/globalLongShortAccountRatio", period, f"global_ls_{period}")
    tls = stats("/futures/data/topLongShortPositionRatio", period, f"top_ls_{period}")
    first_oi = min(int(df["timestamp"].min()) for df in oi.values())
    if first_oi > start:
        progress(f"  LET OP: open interest pas beschikbaar vanaf {pd.to_datetime(first_oi, unit='ms')} "
                 f"(Binance: 30 dagen; de recorder bouwt een langere historie op)")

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
    exchanges = recorded_exchanges(cfg, clock, start)
    if exchanges:
        progress(f"  opgenomen beursdata gebruikt: {', '.join(e.name for e in exchanges)}")
    return market, spot, coinbase, fng, exchanges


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


@dataclass
class Steps:
    """Agent results and market context per backtest step (independent of the decision rules)."""
    times: list
    raw: list            # list[list[AgentResult]] (raw scores, before filter / thresholds)
    ctx: list            # list[MarketContext]     (price, ATR, regime, funding)
    step: str
    agent_params: dict   # agent settings the scores were computed with (minus threshold/weight)


def _agent_params(cfg: dict) -> dict:
    return {name: {k: v for k, v in p.items() if k not in ("threshold", "weight")}
            for name, p in cfg["agents"].items()}


def compute_steps(cfg: dict, sources, start: int, end: int, step: str, progress=print) -> Steps:
    """Run all agents once per step (the slow part of a backtest)."""
    from .agents import build_agents
    from .brokers.base import MemoryStore
    from .brokers.paper import PaperBroker
    from .data.hub import DataHub
    from .engine import Engine

    market, spot, coinbase, fng = sources[:4]
    exchanges = list(sources[4]) if len(sources) > 4 and sources[4] else []
    clock = _Clock(start)
    for s in [market, spot, coinbase, fng, *exchanges]:
        if s is not None:
            s.clock = clock
    c = copy.deepcopy(cfg)
    if coinbase is None:
        c["agents"].setdefault("coinbase_premium", {})["enabled"] = False
    hub = DataHub(market=market, sentiment=fng, news=None, spot=spot, exchanges=exchanges,
                  coinbase=coinbase, options=None, clock=clock)
    engine = Engine(c, hub=hub, broker=PaperBroker(MemoryStore()), agents=build_agents(hub, c), clock=clock)
    step_ms = interval_ms(step)
    n_steps = int((end - start) // step_ms)
    times, raw, ctxs = [], [], []
    for i in range(n_steps + 1):
        clock.t = start + i * step_ms
        try:
            ctx = engine.base_context()
            raw.append(engine.run_agents())
            ctxs.append(ctx)
            times.append(clock.t)
        except Exception as exc:
            log.debug("stap %s mislukt: %s", clock.t, exc)
        if progress and i % max(1, n_steps // 10) == 0:
            progress(f"  scores berekenen {i / max(n_steps, 1) * 100:3.0f}%")
    return Steps(times, raw, ctxs, step, _agent_params(c))


def apply_rules(results: list, cfg: dict) -> list:
    """Re-apply threshold / weight / enabled from cfg to stored raw agent results."""
    from dataclasses import replace

    from .agents import score_to_signal
    out = []
    for r in results:
        p = cfg["agents"].get(r.name) or {}
        if not p.get("enabled", True):
            continue
        thr = float(p.get("threshold", r.threshold))
        out.append(replace(r, threshold=thr, weight=float(p.get("weight", r.weight)),
                           signal=score_to_signal(r.score, thr) if r.ok else 0))
    return out


def replay(cfg: dict, steps: Steps, sources, out_dir: str | Path | None = None,
           i0: int = 0, i1: int | None = None) -> tuple[dict, object]:
    """Run signal filter + Trade agent + paper broker over stored steps (fast).

    out_dir=None: in memory, no journal (parameter sweeps)."""
    from .brokers.base import MemoryStore, StateStore
    from .brokers.paper import PaperBroker
    from .data.hub import DataHub
    from .engine import Engine
    from .trader.models import MarketContext

    out = Path(out_dir) if out_dir else Path(tempfile.gettempdir())
    c = backtest_config(cfg, out)
    if out_dir is None:
        c["paths"] = {"state_file": str(out / "unused_state.json"), "journal_file": None,
                      "control_dir": str(out / "no_controls")}
        c["lightweight_records"] = True
        store = MemoryStore()
    else:
        out.mkdir(parents=True, exist_ok=True)
        for f in ("state.json", "journal.jsonl"):
            (out / f).unlink(missing_ok=True)
        c["paths"]["control_dir"] = str(out / "controls")
        store = StateStore(out / "state.json")
    market = sources[0]
    clock = _Clock(steps.times[i0] if steps.times else 0)
    market.clock = clock
    hub = DataHub(market=market, sentiment=None, clock=clock)
    broker = PaperBroker.from_risk(store, c["risk"])
    engine = Engine(c, hub=hub, broker=broker, agents=[], clock=clock)

    equity_curve = []
    idx = range(i0, len(steps.times) if i1 is None else min(i1, len(steps.times)))
    for i in idx:
        clock.t = steps.times[i]
        try:
            rec = engine.cycle(execute=True, raw=apply_rules(steps.raw[i], c), base_ctx=steps.ctx[i])
            equity_curve.append((clock.t, rec["equity"], rec["price"]))
        except Exception as exc:
            log.debug("replay stap %s mislukt: %s", clock.t, exc)
    if equity_curve:
        last_t, _, last_price = equity_curve[-1]
        if broker.pending:
            broker.cancel_pending("einde backtest")
        if broker.position:   # close at the end so results are comparable
            broker.close(MarketContext(last_price, steps.ctx[idx[-1]].atr, last_t), "einde backtest")
        equity_curve[-1] = (last_t, broker.equity(), last_price)
    report = summarize(broker, equity_curve, float(c["risk"]["paper_starting_equity"]))
    return report, broker


def save_cache(out: Path, steps: Steps, sources) -> Path:
    path = Path(out) / "cache.pkl"
    with open(path, "wb") as fh:
        pickle.dump({"steps": steps, "sources": sources}, fh)
    return path


def load_cache(out: str | Path, cfg: dict | None = None) -> tuple[Steps, tuple]:
    path = Path(out) / "cache.pkl"
    if not path.exists():
        raise FileNotFoundError(f"{path} niet gevonden - draai eerst: python -m btcbot backtest")
    with open(path, "rb") as fh:
        d = pickle.load(fh)
    if cfg is not None and d["steps"].agent_params != _agent_params(backtest_config(cfg, Path(out))):
        log.warning("Agent-instellingen zijn veranderd sinds de backtest; scores komen uit de oude run. "
                    "Draai de backtest opnieuw voor exacte resultaten.")
    return d["steps"], d["sources"]


NOT_IN_BACKTEST = ["orderboek", "nieuws", "Deribit opties", "macro-kalender"]


def run_backtest(cfg: dict, days: float = 21, step: str = "15m", end_ms: int | None = None,
                 out_dir: str | Path | None = None, sources=None, progress=print) -> dict:
    out = Path(out_dir or tempfile.mkdtemp(prefix="backtest_"))
    out.mkdir(parents=True, exist_ok=True)
    c = backtest_config(cfg, out)

    step_ms = interval_ms(step)
    end = end_ms or (int(time.time() * 1000) // step_ms) * step_ms
    start = end - int(days * DAY_MS)
    if sources is None:
        progress(f"Historie downloaden ({days:g} dagen + opwarmperiode) ...")
        sources = download_history(c, start, end, _Clock(start), progress)
    steps = compute_steps(c, sources, start, end, step, progress)
    try:
        save_cache(out, steps, sources)
    except Exception as exc:          # caching is a convenience
        log.warning("Cache opslaan mislukt: %s", exc)
    report, _ = replay(cfg, steps, sources, out_dir=out)
    extra = [] if len(sources) > 4 and sources[4] else ["OKX/Bybit", "gerealiseerde liquidaties"]
    report.update({"days": days, "step": step, "out_dir": str(out), "journal": str(out / "journal.jsonl"),
                   "not_in_backtest": NOT_IN_BACKTEST + extra})
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


def exit_kind(reason: str) -> str:
    """Short, readable category for an exit reason (for the summary)."""
    r = (reason or "").lower()
    for key, kind in (("agents wijzen tegen", "tegenstemmen"), ("gewogen score", "score_tegen"),
                      ("tijdstop", "tijdstop"), ("noodstop", "noodstop"), ("einde", "einde_backtest")):
        if key in r:
            return kind
    return r.split(" ")[0] or "onbekend"


def summarize(broker, equity_curve: list, start_equity: float) -> dict:
    from .brokers.base import trade_results
    fills = broker.trades
    pnls = trade_results(fills)                       # per position (partials summed)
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
    finals = [t for t in fills if not t.partial]
    return {
        "start_equity": start_equity,
        "end_equity": round(end_equity, 2),
        "return_pct": round((end_equity / start_equity - 1) * 100, 2),
        "buy_and_hold_pct": round(bh, 2),
        "trades": len(pnls),
        "winrate_pct": round(len(wins) / len(pnls) * 100, 1) if pnls else 0.0,
        "profit_factor": round(sum(wins) / -sum(losses), 2) if losses and sum(losses) < 0 else None,
        "avg_win": round(sum(wins) / len(wins), 2) if wins else 0.0,
        "avg_loss": round(sum(losses) / len(losses), 2) if losses else 0.0,
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe": None if sharpe is None else round(sharpe, 2),
        "fees": round(sum(t.fees for t in fills), 2),
        "funding": round(sum(t.funding for t in fills), 2),
        "partials": sum(1 for t in fills if t.partial),
        "exit_reasons": pd.Series([exit_kind(t.reason) for t in finals]).value_counts().to_dict() if finals else {},
    }
