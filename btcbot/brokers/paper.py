"""Paper trading: simulated fills, fees and slippage. No real orders."""
from __future__ import annotations

import pandas as pd

from ..trader.models import ClosedTrade, MarketContext, Position, TradePlan
from .base import Broker, StateStore


class PaperBroker(Broker):
    def __init__(self, store: StateStore, starting_equity: float = 1000.0,
                 fee_rate: float = 0.0005, slippage_bps: float = 2.0):
        super().__init__(store)
        self.fee_rate = fee_rate
        self.slippage = slippage_bps / 10_000
        self._extra.setdefault("equity", float(starting_equity))
        self._extra.setdefault("starting_equity", float(starting_equity))

    def equity(self) -> float:
        return float(self._extra["equity"])

    # ---------------------------------------------------------------- fills
    def _fill(self, price: float, side_sign: int) -> float:
        """side_sign +1 = buying (pay more), -1 = selling (receive less)."""
        return price * (1 + side_sign * self.slippage)

    def open(self, plan: TradePlan, ctx: MarketContext) -> Position:
        if self.position:
            raise RuntimeError("Er staat al een positie open")
        direction = 1 if plan.side == "long" else -1
        fill = self._fill(ctx.price, direction)
        fee = fill * plan.qty * self.fee_rate
        self._extra["equity"] = self.equity() - fee
        self.position = Position(
            side=plan.side, qty=plan.qty, entry_price=round(fill, 2),
            stop_loss=plan.stop_loss, take_profit=plan.take_profit,
            initial_stop=plan.stop_loss, leverage=plan.leverage,
            opened_at=ctx.now_ms, last_checked=ctx.now_ms, meta={"entry_fee": fee},
        )
        self.persist()
        return self.position

    def _close_at(self, price: float, ts: int, reason: str, slip: bool = True) -> ClosedTrade:
        pos = self.position
        assert pos is not None
        fill = self._fill(price, -pos.direction) if slip else price
        exit_fee = fill * pos.qty * self.fee_rate
        gross = (fill - pos.entry_price) * pos.qty * pos.direction
        entry_fee = float(pos.meta.get("entry_fee", 0.0))
        self._extra["equity"] = self.equity() + gross - exit_fee
        trade = ClosedTrade(
            side=pos.side, qty=pos.qty, entry_price=pos.entry_price, exit_price=round(fill, 2),
            pnl=round(gross - exit_fee - entry_fee, 4), fees=round(entry_fee + exit_fee, 4),
            reason=reason, opened_at=pos.opened_at, closed_at=ts,
        )
        self.trades.append(trade)
        self.position = None
        self.persist()
        return trade

    def close(self, ctx: MarketContext, reason: str) -> ClosedTrade | None:
        if not self.position:
            return None
        return self._close_at(ctx.price, ctx.now_ms, reason)

    def move_stop(self, new_stop: float) -> None:
        if self.position:
            self.position.stop_loss = new_stop
            self.position.breakeven_done = True
            self.persist()

    # ----------------------------------------------------------------- sync
    def _hit(self, high: float, low: float) -> tuple[float, str] | None:
        pos = self.position
        if pos.direction == 1:
            sl_hit, tp_hit = low <= pos.stop_loss, high >= pos.take_profit
        else:
            sl_hit, tp_hit = high >= pos.stop_loss, low <= pos.take_profit
        if sl_hit:   # conservative: if both hit within one candle, assume the stop
            return pos.stop_loss, "stop_loss"
        if tp_hit:
            return pos.take_profit, "take_profit"
        return None

    def sync(self, ctx: MarketContext, candles_1m: pd.DataFrame | None) -> list[ClosedTrade]:
        if not self.position:
            return []
        pos = self.position
        if candles_1m is not None and len(candles_1m):
            times = candles_1m["open_time"]
            step = int(times.diff().median()) if len(candles_1m) > 1 else 60_000   # candle length
            fresh = candles_1m[times >= pos.last_checked - step]
            for row in fresh.itertuples():
                if row.open_time + step <= pos.opened_at:
                    continue  # candle closed before we entered
                hit = self._hit(row.high, row.low)
                if hit:
                    price, reason = hit
                    return [self._close_at(price, int(row.open_time) + step, reason)]
            pos.last_checked = int(fresh["open_time"].max()) if len(fresh) else ctx.now_ms
        hit = self._hit(ctx.price, ctx.price)
        if hit:
            return [self._close_at(hit[0], ctx.now_ms, hit[1])]
        self.persist()
        return []
