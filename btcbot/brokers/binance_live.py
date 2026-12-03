"""Live execution on Binance USDT-M Futures via ccxt.

!! Test ALTIJD eerst met live.demo: true (Binance demo trading) !!

Flow per trade:
  1. set margin mode + leverage
  2. market order to enter
  3. reduce-only STOP-MARKET (stop loss) and TAKE-PROFIT-MARKET orders on the exchange,
     so the position is protected even if the bot crashes.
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

    def _place_protection(self, side: str, qty: float, stop: float, target: float) -> dict:
        exit_side = "sell" if side == "long" else "buy"
        sl = self.ex.create_order(self.market_symbol, "market", exit_side, qty, None,
                                  {"stopLossPrice": stop, "reduceOnly": True, "workingType": "MARK_PRICE"})
        tp = self.ex.create_order(self.market_symbol, "market", exit_side, qty, None,
                                  {"takeProfitPrice": target, "reduceOnly": True, "workingType": "MARK_PRICE"})
        return {"sl_order_id": sl.get("id"), "tp_order_id": tp.get("id")}

    def open(self, plan: TradePlan, ctx: MarketContext) -> Position:
        if self.position or self._exchange_position():
            raise RuntimeError("Er staat al een positie open")
        try:
            self.ex.set_margin_mode(self.margin_mode, self.market_symbol)
        except Exception as exc:  # already set -> Binance returns an error
            log.debug("set_margin_mode: %s", exc)
        self.ex.set_leverage(plan.leverage, self.market_symbol)

        qty = float(self.ex.amount_to_precision(self.market_symbol, plan.qty))
        order = self.ex.create_order(self.market_symbol, "market",
                                     "buy" if plan.side == "long" else "sell", qty)
        entry = float(order.get("average") or order.get("price") or ctx.price)
        try:
            ids = self._place_protection(plan.side, qty, plan.stop_loss, plan.take_profit)
        except Exception:
            log.exception("SL/TP plaatsen mislukt - positie wordt direct gesloten")
            self.ex.create_order(self.market_symbol, "market",
                                 "sell" if plan.side == "long" else "buy", qty, None, {"reduceOnly": True})
            raise
        self.position = Position(
            side=plan.side, qty=qty, entry_price=entry, stop_loss=plan.stop_loss,
            take_profit=plan.take_profit, initial_stop=plan.stop_loss, leverage=plan.leverage,
            opened_at=ctx.now_ms, last_checked=ctx.now_ms, meta=ids,
        )
        self.persist()
        return self.position

    def _record_close(self, exit_price: float, ts: int, reason: str) -> ClosedTrade:
        pos = self.position
        gross = (exit_price - pos.entry_price) * pos.qty * pos.direction
        fees = (pos.entry_price + exit_price) * pos.qty * self.fee_rate   # estimate
        trade = ClosedTrade(pos.side, pos.qty, pos.entry_price, exit_price, round(gross - fees, 4),
                            round(fees, 4), reason, pos.opened_at, ts)
        self.trades.append(trade)
        self.position = None
        self.persist()
        return trade

    def close(self, ctx: MarketContext, reason: str) -> ClosedTrade | None:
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
        """If our journal has a position but the exchange doesn't, SL or TP was hit."""
        if not self.position:
            return []
        if self._exchange_position():
            return []
        pos = self.position
        price = self._exit_fill_price(pos)
        if price is None:  # fallback: whichever level is closest to the current price
            price = min((pos.stop_loss, pos.take_profit), key=lambda lvl: abs(lvl - ctx.price))
        reason = "take_profit" if (price - pos.entry_price) * pos.direction > 0 else "stop_loss"
        self._cancel_all()  # remove the leftover SL or TP
        return [self._record_close(price, ctx.now_ms, f"{reason} (exchange)")]
