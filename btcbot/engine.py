"""Orchestrates one cycle: 5 agents -> Trade agent -> broker."""
from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .agents import Agent, AgentResult, build_agents
from .brokers.base import Broker, StateStore
from .data.hub import DataHub
from .indicators import atr
from .regime import RegimeDetector
from .signals import SignalFilter
from .trader.models import MarketContext
from .trader.risk import RiskManager
from .trader import trade_agent as ta

log = logging.getLogger(__name__)


def build_broker(cfg: dict) -> Broker:
    store = StateStore(cfg["paths"]["state_file"])
    risk = cfg["risk"]
    if cfg["mode"] == "live":
        from .brokers.binance_live import BinanceLiveBroker
        return BinanceLiveBroker(store, cfg["symbol"], demo=cfg["live"]["demo"],
                                 margin_mode=cfg["live"]["margin_mode"], fee_rate=risk["fee_rate"])
    from .brokers.paper import PaperBroker
    return PaperBroker(store, risk["paper_starting_equity"], risk["fee_rate"], risk["slippage_bps"])


class Engine:
    def __init__(self, cfg: dict, hub: DataHub | None = None, broker: Broker | None = None,
                 agents: list[Agent] | None = None, clock=None):
        self.cfg = cfg
        self.symbol = cfg["symbol"]
        self.hub = hub or DataHub.from_config(cfg)
        if clock is not None:
            self.hub.clock = clock
        self.clock = self.hub.now_ms
        self.signal_filter = SignalFilter(cfg.get("signal_filter"))
        self.regime_detector = RegimeDetector(cfg.get("regime"))
        self._last_slot: int | None = None
        self.agents = agents if agents is not None else build_agents(self.hub, cfg)
        self.broker = broker or build_broker(cfg)
        self.trade_agent = ta.TradeAgent(cfg["trade_agent"], RiskManager(cfg["risk"]))
        self.journal = Path(cfg["paths"]["journal_file"])

    # ------------------------------------------------------------ steps
    def run_agents(self) -> list[AgentResult]:
        if not self.cfg.get("parallel_agents", True):   # backtest: no network, threads only cost time
            return [a.run() for a in self.agents]
        with ThreadPoolExecutor(max_workers=len(self.agents) or 1) as pool:
            return list(pool.map(lambda a: a.run(), self.agents))

    def _signal_slot(self, now_ms: int) -> bool:
        """True once per candle of `decide_on_candle_close` (e.g. every 15m close)."""
        tf = self.cfg.get("decide_on_candle_close")
        if not tf:
            return True
        from .timeutil import interval_ms   # noqa: WPS433
        slot = now_ms // interval_ms(tf)
        if slot != self._last_slot:
            self._last_slot = slot
            return True
        return False

    def market_context(self) -> MarketContext:
        r = self.cfg["risk"]
        now = self.clock()
        kl = self.hub.market.klines(self.symbol, r["atr_timeframe"], limit=max(250, r["atr_period"] * 5))
        kl = kl[kl["close_time"] < now].reset_index(drop=True)
        price = self.hub.market.last_price(self.symbol)
        regime = self.regime_detector.detect(kl)
        block = self.hub.macro.entry_block(now) if self.hub.macro is not None else None
        return MarketContext(price=price, atr=float(atr(kl, r["atr_period"]).iloc[-1]), now_ms=now,
                             signal_slot=self._signal_slot(now), entry_block=block, regime=regime)

    def cycle(self, execute: bool = True) -> dict:
        raw = self.run_agents()
        ctx = self.market_context()
        filtered = self.signal_filter.apply(raw, update=ctx.signal_slot)
        results = self.regime_detector.apply(filtered, ctx.regime)

        closed = []
        if execute and self.broker.position:
            candles = self.hub.market.klines(self.symbol, self.cfg.get("sync_interval", "1m"), limit=180)
            closed = self.broker.sync(ctx, candles)

        account = self.broker.account_state(ctx.now_ms)
        decision = self.trade_agent.decide(results, self.broker.position, ctx, account)

        executed = None
        if execute:
            executed = self._execute(decision, ctx)

        record = {
            "ts": ctx.now_ms,
            "price": ctx.price,
            "atr": round(ctx.atr, 2),
            "agents": [r.to_dict() for r in results],
            "regime": ctx.regime.to_dict() if ctx.regime is not None else None,
            "signal_slot": ctx.signal_slot,
            "entry_block": ctx.entry_block,
            "decision": decision.to_dict(),
            "closed_by_sl_tp": [t.to_dict() for t in closed],
            "executed": executed,
            "equity": round(self.broker.equity(), 2),
            "position": self.broker.position.to_dict() if self.broker.position else None,
        }
        self._journal(record)
        return record

    def _execute(self, d: ta.Decision, ctx: MarketContext) -> dict | None:
        try:
            if d.action in (ta.OPEN_LONG, ta.OPEN_SHORT) and d.plan:
                pos = self.broker.open(d.plan, ctx)
                return {"opened": pos.to_dict()}
            if d.action == ta.CLOSE:
                trade = self.broker.close(ctx, d.reason)
                return {"closed": trade.to_dict() if trade else None}
            if d.action == ta.MOVE_STOP and d.new_stop is not None:
                self.broker.move_stop(d.new_stop)
                return {"moved_stop": d.new_stop}
        except Exception as exc:
            log.exception("Uitvoeren van %s mislukt", d.action)
            return {"error": f"{type(exc).__name__}: {exc}"}
        return None

    def _journal(self, record: dict) -> None:
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        with self.journal.open("a") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

    # ------------------------------------------------------------- loop
    def run_forever(self, on_cycle=None) -> None:
        interval = float(self.cfg["loop_interval_seconds"])
        while True:
            started = time.monotonic()
            try:
                record = self.cycle(execute=True)
                if on_cycle:
                    on_cycle(record)
            except Exception:
                log.exception("Cyclus mislukt, volgende poging over %ss", interval)
            time.sleep(max(1.0, interval - (time.monotonic() - started)))
