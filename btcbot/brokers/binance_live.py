"""Live execution on Binance USDT-M Futures via ccxt.

!! Test ALTIJD eerst met live.demo: true (Binance demo trading) !!

Flow per trade:
  1. set margin mode + leverage
  2. enter: market order, or a post-only LIMIT order (maker fee) that rests until it
     fills or expires (limit pullback entry)
  3. reduce-only STOP-MARKET (stop loss) and TAKE-PROFIT-MARKET orders on the exchange,
     so the position is protected even if the bot crashes. With a partial take-profit
     there are two TP orders: part of the size at TP1, the rest at the final target.
"""
from __future__ import annotations

import logging
import os

import pandas as pd

from ..trader.models import ClosedTrade, MarketContext, Position, TradePlan
from .base import Broker, StateStore

log = logging.getLogger(__name__)


class BinanceLiveBroker(Broker):
    def __init__(self, store: StateStore, symbol: str = "BTCUSDT", demo: bool = True,
                 margin_mode: str = "isolated", fee_rate: float = 0.0005):
        super().__init__(store)
        try:
            import ccxt  # noqa: WPS433 - optional dependency
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Installeer ccxt voor live trading: pip install ccxt") from exc

        key, secret = os.getenv("BINANCE_API_KEY"), os.getenv("BINANCE_API_SECRET")
        if not key or not secret:
            raise RuntimeError("BINANCE_API_KEY en BINANCE_API_SECRET ontbreken (zie .env.example)")

        self.ex = ccxt.binanceusdm({"apiKey": key, "secret": secret, "enableRateLimit": True})
        if demo:
            self.ex.enable_demo_trading(True)
        self.ex.load_markets()
        self.market_symbol = self.ex.market(symbol)["symbol"]  # e.g. "BTC/USDT:USDT"
        self.margin_mode = margin_mode
        self.fee_rate = fee_rate
        self.events: list[dict] = []
        log.warning("LIVE broker actief (%s) op %s", "DEMO" if demo else "ECHT GELD", self.market_symbol)

    # ------------------------------------------------------------ account
    def equity(self) -> float:
        bal = self.ex.fetch_balance()
        return float(bal["total"].get("USDT", 0.0))

    def _exchange_position(self) -> dict | None:
        for p in self.ex.fetch_positions([self.market_symbol]):
            if abs(float(p.get("contracts") or 0)) > 0:
                return p
        return None

    # ------------------------------------------------------------ orders
    def _cancel_all(self) -> None:
        """Cancel regular AND conditional (algo: SL/TP) orders - Binance keeps them separate."""
        for params in ({}, {"trigger": True}):
            try:
                self.ex.cancel_all_orders(self.market_symbol, params)
            except Exception as exc:
                log.warning("Orders annuleren mislukt (%s): %s", params or "normaal", exc)

    def _amount(self, qty: float) -> float:
        return float(self.ex.amount_to_precision(self.market_symbol, qty))

    def _place_protection(self, side: str, qty: float, stop: float, target: float,
                          partial_tp: float | None = None, partial_qty: float = 0.0) -> dict:
        exit_side = "sell" if side == "long" else "buy"
        sl = self.ex.create_order(self.market_symbol, "market", exit_side, qty, None,
                                  {"stopLossPrice": stop, "reduceOnly": True, "workingType": "MARK_PRICE"})
        ids = {"sl_order_id": sl.get("id")}
        rest = qty
        if partial_tp and 0 < partial_qty < qty:
            tp1 = self.ex.create_order(self.market_symbol, "market", exit_side, partial_qty, None,
                                       {"takeProfitPrice": partial_tp, "reduceOnly": True,
                                        "workingType": "MARK_PRICE"})
            ids["tp1_order_id"] = tp1.get("id")
            rest = self._amount(qty - partial_qty)
        tp = self.ex.create_order(self.market_symbol, "market", exit_side, rest, None,
                                  {"takeProfitPrice": target, "reduceOnly": True, "workingType": "MARK_PRICE"})
        ids["tp_order_id"] = tp.get("id")
        return ids

    def _prepare(self, plan: TradePlan) -> None:
        try:
            self.ex.set_margin_mode(self.margin_mode, self.market_symbol)
        except Exception as exc:  # already set -> Binance returns an error
            log.debug("set_margin_mode: %s", exc)
        self.ex.set_leverage(plan.leverage, self.market_symbol)

    def _protect_new_position(self, plan: TradePlan, qty: float, entry: float, ts: int) -> Position:
        """Place SL/TP for a fresh position; flatten immediately if that fails."""
        partial_qty = 0.0
        if plan.partial_tp and plan.partial_qty > 0:
            partial_qty = self._amount(qty * plan.partial_qty / plan.qty) if plan.qty else 0.0
            if partial_qty <= 0 or partial_qty >= qty:
                partial_qty = 0.0
        try:
            ids = self._place_protection(plan.side, qty, plan.stop_loss, plan.take_profit,
                                         plan.partial_tp, partial_qty)
        except Exception:
            log.exception("SL/TP plaatsen mislukt - positie wordt direct gesloten")
            self._cancel_all()
            self.ex.create_order(self.market_symbol, "market",
                                 "sell" if plan.side == "long" else "buy", qty, None, {"reduceOnly": True})
            raise
        self.position = Position(
            side=plan.side, qty=qty, entry_price=entry, stop_loss=plan.stop_loss,
            take_profit=plan.take_profit, initial_stop=plan.stop_loss, leverage=plan.leverage,
            opened_at=ts, last_checked=ts, meta={**ids, "notes": plan.notes}, initial_qty=qty,
            partial_tp=plan.partial_tp if partial_qty else None, best_price=entry,
        )
        if partial_qty:
            self.position.meta["partial_qty"] = partial_qty
        self.persist()
        return self.position

    def open(self, plan: TradePlan, ctx: MarketContext) -> Position:
        if self.position or self._exchange_position():
            raise RuntimeError("Er staat al een positie open")
        self._prepare(plan)
        qty = self._amount(plan.qty)
        order = self.ex.create_order(self.market_symbol, "market",
                                     "buy" if plan.side == "long" else "sell", qty)
        entry = float(order.get("average") or order.get("price") or ctx.price)
        return self._protect_new_position(plan, qty, entry, ctx.now_ms)

    # ------------------------------------------------------- limit entries
    def place_entry(self, plan: TradePlan, ctx: MarketContext) -> TradePlan:
        """Post-only limit order (always maker; Binance rejects it if it would fill immediately)."""
        if self.position or self.pending or self._exchange_position():
            raise RuntimeError("Er staat al een positie of order open")
        self._prepare(plan)
        qty = self._amount(plan.qty)
        price = float(self.ex.price_to_precision(self.market_symbol, plan.entry_price))
        order = self.ex.create_order(self.market_symbol, "limit", "buy" if plan.side == "long" else "sell",
                                     qty, price, {"postOnly": True})
        plan.qty, plan.entry_price = qty, price
        plan.notes.update({"order_id": order.get("id"), "placed_at": ctx.now_ms})
        self.pending = plan
        self.persist()
        return plan

    def _cancel_entry_order(self) -> None:
        oid = self.pending.notes.get("order_id") if self.pending else None
        if oid:
            try:
                self.ex.cancel_order(oid, self.market_symbol)
            except Exception as exc:   # already filled / cancelled
                log.debug("cancel entry order: %s", exc)

    def cancel_pending(self, reason: str = "") -> None:
        if not self.pending:
            return
        self._cancel_entry_order()
        exch = self._exchange_position()
        if exch:   # filled while we were cancelling: protect what we have
            self._adopt_fill(exch, self.clock_ms())
            return
        self.events.append({"event": "entry_cancelled", "reason": reason})
        super().cancel_pending(reason)

    def clock_ms(self) -> int:
        import time
        return int(time.time() * 1000)

    def _adopt_fill(self, exch: dict, ts: int) -> Position:
        plan = self.pending
        self._cancel_entry_order()            # rest of a partially filled order
        qty = abs(float(exch["contracts"]))
        entry = float(exch.get("entryPrice") or plan.entry_price)
        self.pending = None
        self.events.append({"event": "entry_filled", "side": plan.side, "price": entry, "qty": qty})
        return self._protect_new_position(plan, qty, entry, ts)

    def _sync_pending(self, ctx: MarketContext) -> None:
        exch = self._exchange_position()
        if exch:
            self._adopt_fill(exch, ctx.now_ms)
            return
        plan = self.pending
        if plan.expires_at and ctx.now_ms >= plan.expires_at:
            self.cancel_pending("niet gevuld binnen de geldigheid")
            return
        oid = plan.notes.get("order_id")
        if oid:
            try:
                status = (self.ex.fetch_order(oid, self.market_symbol) or {}).get("status")
            except Exception as exc:
                log.debug("fetch_order: %s", exc)
                return
            if status in ("canceled", "cancelled", "expired", "rejected"):
                self.events.append({"event": "entry_cancelled", "reason": f"order {status} (post-only)"})
                Broker.cancel_pending(self, status)

    def _record_close(self, exit_price: float, ts: int, reason: str, qty: float | None = None) -> ClosedTrade:
        pos = self.position
        qty = pos.qty if qty is None else qty
        exit_price = round(exit_price, 2)
        partial = qty < pos.qty - 1e-12
        gross = (exit_price - pos.entry_price) * qty * pos.direction
        fees = (pos.entry_price + exit_price) * qty * self.fee_rate   # estimate
        trade = ClosedTrade(pos.side, qty, pos.entry_price, exit_price, round(gross - fees, 4),
                            round(fees, 4), reason, pos.opened_at, ts, partial=partial)
        self.trades.append(trade)
        if partial:
            pos.qty = round(pos.qty - qty, 8)
            pos.partial_done = True
            pos.realized_pnl += trade.pnl
        else:
            self.position = None
        self.persist()
        return trade

    def close(self, ctx: MarketContext, reason: str) -> ClosedTrade | None:
        if self.pending and not self.position:
            self.cancel_pending(reason)
        if not self.position:
            return None
        self._cancel_all()
        exch = self._exchange_position()
        exit_price = ctx.price
        if exch:
            order = self.ex.create_order(self.market_symbol, "market",
                                         "sell" if self.position.side == "long" else "buy",
                                         abs(float(exch["contracts"])), None, {"reduceOnly": True})
            exit_price = float(order.get("average") or order.get("price") or ctx.price)
        return self._record_close(exit_price, ctx.now_ms, reason)

    def move_stop(self, new_stop: float) -> None:
        pos = self.position
        if not pos:
            return
        old_id = pos.meta.get("sl_order_id")
        exit_side = "sell" if pos.side == "long" else "buy"
        new = self.ex.create_order(self.market_symbol, "market", exit_side, pos.qty, None,
                                   {"stopLossPrice": new_stop, "reduceOnly": True, "workingType": "MARK_PRICE"})
        if old_id:
            try:
                self.ex.cancel_order(old_id, self.market_symbol, {"trigger": True})
            except Exception as exc:
                log.warning("Oude stop annuleren mislukt: %s", exc)
        pos.meta["sl_order_id"] = new.get("id")
        pos.stop_loss = new_stop
        pos.breakeven_done = True
        self.persist()

    def _exit_fill_price(self, pos: Position) -> float | None:
        """Volume-weighted price of our closing fills since the position was opened."""
        exit_side = "sell" if pos.side == "long" else "buy"
        try:
            fills = [t for t in self.ex.fetch_my_trades(self.market_symbol, since=pos.opened_at)
                     if t.get("side") == exit_side]
        except Exception as exc:
            log.warning("fetch_my_trades mislukt: %s", exc)
            return None
        qty = sum(float(t["amount"]) for t in fills)
        if qty <= 0:
            return None
        return sum(float(t["price"]) * float(t["amount"]) for t in fills) / qty

    def sync(self, ctx: MarketContext, candles_1m: pd.DataFrame | None) -> list[ClosedTrade]:
        """Detect fills of a resting entry, a partial take-profit, and SL/TP hits."""
        if self.pending and not self.position:
            self._sync_pending(ctx)
            return []
        if not self.position:
            return []
        exch = self._exchange_position()
        pos = self.position
        if exch:
            remaining = abs(float(exch["contracts"]))
            if remaining < pos.qty - 1e-9 and pos.partial_tp and not pos.partial_done:
                return [self._record_close(pos.partial_tp, ctx.now_ms, "partial_tp (exchange)",
                                           qty=round(pos.qty - remaining, 8))]
            return []
        price = self._exit_fill_price(pos)
        if price is not None and pos.partial_done:
            # the fills include the earlier partial take-profit: take it out of the average
            total, part = pos.initial_qty or pos.qty, (pos.initial_qty or pos.qty) - pos.qty
            if total > part > 0:
                price = (price * total - pos.partial_tp * part) / (total - part)
        if price is None:  # fallback: whichever level is closest to the current price
            price = min((pos.stop_loss, pos.take_profit), key=lambda lvl: abs(lvl - ctx.price))
        reason = "take_profit" if (price - pos.entry_price) * pos.direction > 0 else "stop_loss"
        self._cancel_all()  # remove the leftover SL or TP
        return [self._record_close(price, ctx.now_ms, f"{reason} (exchange)")]
