"""Orchestrates one cycle: agents -> signal filter -> regime -> Trade agent -> broker."""
from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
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
    return PaperBroker.from_risk(store, risk)


def control_dir(cfg: dict) -> Path:
    """Folder with the dashboard's control files (PAUSE, CLOSE_NOW)."""
    return Path(cfg["paths"].get("control_dir") or Path(cfg["paths"]["state_file"]).parent)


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
        jf = cfg["paths"].get("journal_file")
        self.journal = Path(jf) if jf else None
        self._last_record_ms = 0.0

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

    def base_context(self) -> MarketContext:
        """Price, ATR, regime and funding: everything that does not depend on the decision rules."""
        r = self.cfg["risk"]
        now = self.clock()
        kl = self.hub.market.klines(self.symbol, r["atr_timeframe"], limit=max(250, r["atr_period"] * 5))
        kl = kl[kl["close_time"] < now].reset_index(drop=True)
        price = self.hub.market.last_price(self.symbol)
        try:
            funding = float(self.hub.market.premium_index(self.symbol)["funding_rate"])
        except Exception:
            funding = 0.0
        return MarketContext(price=price, atr=float(atr(kl, r["atr_period"]).iloc[-1]), now_ms=now,
                             regime=self.regime_detector.detect(kl), funding_rate=funding)

    def market_context(self, base: MarketContext | None = None) -> MarketContext:
        ctx = replace(base) if base is not None else self.base_context()
        ctx.signal_slot = self._signal_slot(ctx.now_ms)
        ctx.entry_block = self.hub.macro.entry_block(ctx.now_ms) if self.hub.macro is not None else None
        if (control_dir(self.cfg) / "PAUSE").exists():
            ctx.entry_block = "Gepauzeerd via dashboard - geen nieuwe trades"
        return ctx

    def _emergency_close(self, ctx: MarketContext) -> dict | None:
        """CLOSE_NOW file (dashboard 'noodstop'): close everything and pause."""
        flag = control_dir(self.cfg) / "CLOSE_NOW"
        if not flag.exists():
            return None
        out: dict = {"emergency": True}
        try:
            if self.broker.pending:
                self.broker.cancel_pending("noodstop")
                out["cancelled_entry"] = True
            if self.broker.position:
                trade = self.broker.close(ctx, "noodstop (dashboard)")
                out["closed"] = trade.to_dict() if trade else None
        except Exception as exc:
            log.exception("Noodstop mislukt")
            return {"error": f"Noodstop mislukt: {exc}"}
        (control_dir(self.cfg) / "PAUSE").touch()
        flag.unlink(missing_ok=True)
        return out

    def _update_best_price(self, candles, ctx: MarketContext) -> None:
        pos = self.broker.position
        if pos is None:
            return
        prices = [ctx.price]
        if candles is not None and len(candles):
            after = candles[candles["open_time"] >= pos.opened_at]
            if len(after):
                prices += [float(after["high"].max()), float(after["low"].min())]
        best = max(prices) if pos.direction == 1 else min(prices)
        if not pos.best_price or (best - pos.best_price) * pos.direction > 0:
            pos.best_price = round(best, 2)

    def cycle(self, execute: bool = True, raw: list[AgentResult] | None = None,
              base_ctx: MarketContext | None = None) -> dict:
        """One round. `raw`/`base_ctx` replay stored agent results (optimizer) instead of fetching."""
        raw = self.run_agents() if raw is None else raw
        ctx = self.market_context(base_ctx)
        filtered = self.signal_filter.apply(raw, update=ctx.signal_slot)
        results = self.regime_detector.apply(filtered, ctx.regime)

        closed, executed = [], None
        if execute:
            executed = self._emergency_close(ctx)
        if execute and (self.broker.position or self.broker.pending):
            candles = self.hub.market.klines(self.symbol, self.cfg.get("sync_interval", "1m"), limit=180)
            closed = self.broker.sync(ctx, candles)
            self._update_best_price(candles, ctx)

        account = self.broker.account_state(ctx.now_ms)
        decision = self.trade_agent.decide(results, self.broker.position, ctx, account)

        if execute and executed is None:
            executed = self._execute(decision, ctx)

        if self.journal is None and self.cfg.get("lightweight_records"):
            # optimizer sweeps: skip serializing every agent's details
            if hasattr(self.broker, "events"):
                self.broker.events.clear()
            return {"ts": ctx.now_ms, "price": ctx.price, "equity": self.broker.equity(),
                    "decision": {"action": decision.action}, "closed_by_sl_tp": closed}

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
            "broker_events": list(getattr(self.broker, "events", []) or []),
            "equity": round(self.broker.equity(), 2),
            "position": self.broker.position.to_dict() if self.broker.position else None,
            "pending": self.broker.pending.to_dict() if self.broker.pending else None,
        }
        if hasattr(self.broker, "events"):
            self.broker.events.clear()
        self._journal(record)
        return record

    def _execute(self, d: ta.Decision, ctx: MarketContext) -> dict | None:
        try:
            if d.action in (ta.OPEN_LONG, ta.OPEN_SHORT) and d.plan:
                if d.plan.entry_type == "limit":
                    plan = self.broker.place_entry(d.plan, ctx)
                    return {"entry_order": plan.to_dict()}
                pos = self.broker.open(d.plan, ctx)
                return {"opened": pos.to_dict()}
            if d.action == ta.CANCEL_ENTRY:
                self.broker.cancel_pending(d.reason)
                return {"cancelled_entry": d.reason}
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
        if self.journal is None:
            return
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        with self.journal.open("a") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

    # ------------------------------------------------------------- loop
    def run_forever(self, on_cycle=None) -> None:
        interval = float(self.cfg["loop_interval_seconds"])
        rec_cfg = self.cfg.get("recorder") or {}
        last_record = 0.0
        if (self.cfg.get("publish") or {}).get("enabled"):     # GitHub Pages snapshot in the background
            import threading
            from .publish import publish_forever
            threading.Thread(target=publish_forever, args=(self.cfg,), daemon=True, name="publish").start()
        while True:
            started = time.monotonic()
            try:
                record = self.cycle(execute=True)
                if on_cycle:
                    on_cycle(record)
            except Exception:
                log.exception("Cyclus mislukt, volgende poging over %ss", interval)
            if rec_cfg.get("enabled", True) and time.monotonic() - last_record >= \
                    float(rec_cfg.get("interval_minutes", 60)) * 60:
                last_record = time.monotonic()
                try:
                    from .recorder import record_once
                    record_once(self.cfg)
                except Exception:
                    log.exception("Data-recorder mislukt")
            time.sleep(max(1.0, interval - (time.monotonic() - started)))
