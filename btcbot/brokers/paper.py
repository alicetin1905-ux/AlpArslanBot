"""Paper trading: simulated fills, fees, slippage and funding. No real orders.

Cost model (closer to reality than a flat fee):
  * market orders (entry, stop-loss, manual close): taker fee + slippage
    slippage = base + a fraction of the ATR (fast markets slip more) + size impact
  * limit orders (limit entry, take-profit, partial take-profit): maker fee, no slippage
  * funding every 8 hours (00/08/16 UTC): longs pay a positive rate, shorts receive it
"""
from __future__ import annotations

import pandas as pd

from ..trader.models import ClosedTrade, MarketContext, Position, TradePlan
from .base import Broker, StateStore

FUNDING_INTERVAL_MS = 8 * 3_600_000


class PaperBroker(Broker):
    def __init__(self, store: StateStore, starting_equity: float = 1000.0,
                 fee_rate: float = 0.0005, slippage_bps: float = 2.0, maker_fee_rate: float | None = None,
                 slippage_atr_frac: float = 0.0, slippage_per_million: float = 0.0,
                 funding: bool = True):
        super().__init__(store)
        self.fee_rate = fee_rate
        self.maker_fee_rate = fee_rate if maker_fee_rate is None else maker_fee_rate
        self.slippage_bps = float(slippage_bps)
        self.slippage_atr_frac = float(slippage_atr_frac)
        self.slippage_per_million = float(slippage_per_million)
        self.funding = funding
        self.events: list[dict] = []          # fills / cancels since the last cycle (for the journal)
        self._funding_rate = 0.0
        self._atr = 0.0
        self._extra.setdefault("equity", float(starting_equity))
        self._extra.setdefault("starting_equity", float(starting_equity))

    @classmethod
    def from_risk(cls, store: StateStore, risk: dict) -> "PaperBroker":
        return cls(store, risk["paper_starting_equity"], risk["fee_rate"], risk["slippage_bps"],
                   maker_fee_rate=risk.get("maker_fee_rate"),
                   slippage_atr_frac=risk.get("slippage_atr_frac", 0.0),
                   slippage_per_million=risk.get("slippage_per_million", 0.0),
                   funding=bool(risk.get("paper_funding", True)))

    def equity(self) -> float:
        return float(self._extra["equity"])

    def _add_equity(self, amount: float) -> None:
        self._extra["equity"] = self.equity() + amount

    # ---------------------------------------------------------------- fills
    def slippage_frac(self, price: float, qty: float, atr: float | None = None) -> float:
        atr = self._atr if atr is None else atr
        bps = self.slippage_bps
        if atr and price:
            bps += self.slippage_atr_frac * atr / price * 10_000
        bps += self.slippage_per_million * qty * price / 1_000_000
        return bps / 10_000

    def _market_fill(self, price: float, side_sign: int, qty: float) -> float:
        """side_sign +1 = buying (pay more), -1 = selling (receive less)."""
        return price * (1 + side_sign * self.slippage_frac(price, qty))

    def _new_position(self, plan: TradePlan, fill: float, ts: int, fee: float) -> Position:
        self._add_equity(-fee)
        self.position = Position(
            side=plan.side, qty=plan.qty, entry_price=round(fill, 2),
            stop_loss=plan.stop_loss, take_profit=plan.take_profit,
            initial_stop=plan.stop_loss, leverage=plan.leverage,
            opened_at=ts, last_checked=ts, meta={"entry_fee": fee, "notes": plan.notes},
            initial_qty=plan.qty, partial_tp=plan.partial_tp if plan.partial_qty > 0 else None,
            best_price=round(fill, 2), last_funding_ms=ts,
        )
        if plan.partial_qty > 0:
            self.position.meta["partial_qty"] = plan.partial_qty
        return self.position

    def open(self, plan: TradePlan, ctx: MarketContext) -> Position:
        if self.position:
            raise RuntimeError("Er staat al een positie open")
        self._atr = ctx.atr
        direction = 1 if plan.side == "long" else -1
        fill = self._market_fill(ctx.price, direction, plan.qty)
        pos = self._new_position(plan, fill, ctx.now_ms, fill * plan.qty * self.fee_rate)
        self.persist()
        return pos

    def place_entry(self, plan: TradePlan, ctx: MarketContext) -> TradePlan:
        if self.position or self.pending:
            raise RuntimeError("Er staat al een positie of order open")
        plan.notes["placed_at"] = ctx.now_ms
        self.pending = plan
        self.persist()
        return plan

    def cancel_pending(self, reason: str = "") -> None:
        if self.pending:
            self.events.append({"event": "entry_cancelled", "reason": reason, "price": self.pending.entry_price})
        super().cancel_pending(reason)

    # --------------------------------------------------------------- funding
    def _accrue_funding(self, until_ms: int) -> None:
        pos = self.position
        if not self.funding or pos is None:
            return
        t = (pos.last_funding_ms // FUNDING_INTERVAL_MS + 1) * FUNDING_INTERVAL_MS
        while t <= until_ms:
            if t > pos.opened_at:
                cost = pos.qty * pos.entry_price * self._funding_rate * pos.direction
                pos.funding_paid += cost
                self._add_equity(-cost)
            t += FUNDING_INTERVAL_MS
        pos.last_funding_ms = max(pos.last_funding_ms, until_ms)

    # ----------------------------------------------------------------- close
    def _close_at(self, price: float, ts: int, reason: str, slip: bool = True, maker: bool = False,
                  qty: float | None = None) -> ClosedTrade:
        pos = self.position
        assert pos is not None
        self._accrue_funding(ts)
        qty = pos.qty if qty is None else min(qty, pos.qty)
        partial = qty < pos.qty - 1e-12
        fill = self._market_fill(price, -pos.direction, qty) if slip else price
        exit_fee = fill * qty * (self.maker_fee_rate if maker else self.fee_rate)
        gross = (fill - pos.entry_price) * qty * pos.direction
        initial = pos.initial_qty or pos.qty
        entry_fee_total = float(pos.meta.get("entry_fee", 0.0))
        done_fee = float(pos.meta.get("entry_fee_booked", 0.0))
        entry_fee = entry_fee_total * qty / initial if partial else entry_fee_total - done_fee
        funding = 0.0 if partial else pos.funding_paid - float(pos.meta.get("funding_booked", 0.0))
        self._add_equity(gross - exit_fee)
        pnl = gross - exit_fee - entry_fee - funding
        trade = ClosedTrade(
            side=pos.side, qty=round(qty, 8), entry_price=pos.entry_price, exit_price=round(fill, 2),
            pnl=round(pnl, 4), fees=round(entry_fee + exit_fee, 4), reason=reason,
            opened_at=pos.opened_at, closed_at=ts, funding=round(funding, 4), partial=partial,
        )
        self.trades.append(trade)
        if partial:
            pos.qty = round(pos.qty - qty, 8)
            pos.partial_done = True
            pos.realized_pnl += pnl
            pos.meta["entry_fee_booked"] = done_fee + entry_fee
        else:
            self.position = None
        self.persist()
        return trade

    def close(self, ctx: MarketContext, reason: str) -> ClosedTrade | None:
        if not self.position:
            return None
        self._atr, self._funding_rate = ctx.atr, ctx.funding_rate
        return self._close_at(ctx.price, ctx.now_ms, reason)

    def move_stop(self, new_stop: float) -> None:
        if self.position:
            self.position.stop_loss = new_stop
            self.position.breakeven_done = True
            self.persist()

    # ------------------------------------------------------------------ sync
    def _check_levels(self, high: float, low: float, ts: int, closed: list) -> bool:
        """Apply SL / partial TP / TP for one candle. True when the position is gone."""
        pos = self.position
        d = pos.direction
        sl_hit = low <= pos.stop_loss if d == 1 else high >= pos.stop_loss
        if sl_hit:   # conservative: when the stop and a target are in one candle, assume the stop
            closed.append(self._close_at(pos.stop_loss, ts, "stop_loss"))
            return True
        if pos.partial_tp and not pos.partial_done:
            if (high >= pos.partial_tp) if d == 1 else (low <= pos.partial_tp):
                qty = float(pos.meta.get("partial_qty", 0.0))
                if 0 < qty < pos.qty:
                    closed.append(self._close_at(pos.partial_tp, ts, "partial_tp", slip=False, maker=True, qty=qty))
        if (high >= pos.take_profit) if d == 1 else (low <= pos.take_profit):
            closed.append(self._close_at(pos.take_profit, ts, "take_profit", slip=False, maker=True))
            return True
        return False

    def _fill_pending(self, row, step: int) -> bool:
        plan = self.pending
        limit = plan.entry_price
        if plan.side == "long" and row.low <= limit:
            fill = min(limit, row.open)          # gap through the limit fills at the open
        elif plan.side == "short" and row.high >= limit:
            fill = max(limit, row.open)
        else:
            return False
        self.pending = None
        pos = self._new_position(plan, fill, int(row.open_time), fill * plan.qty * self.maker_fee_rate)
        self.events.append({"event": "entry_filled", "side": plan.side, "price": round(fill, 2),
                            "qty": plan.qty})
        return pos is not None

    def sync(self, ctx: MarketContext, candles_1m: pd.DataFrame | None) -> list[ClosedTrade]:
        self._atr, self._funding_rate = ctx.atr, ctx.funding_rate
        closed: list[ClosedTrade] = []
        if not self.position and not self.pending:
            return closed
        rows = []
        step = 60_000
        if candles_1m is not None and len(candles_1m):
            times = candles_1m["open_time"]
            if len(candles_1m) > 1:
                step = int(times.diff().median())          # candle length
            rows = list(candles_1m.itertuples())

        if self.pending:
            placed = int(self.pending.notes.get("placed_at", 0))
            for i, row in enumerate(rows):
                if row.open_time < placed:
                    continue
                if self._fill_pending(row, step):
                    # same candle: only the stop counts (we don't know the order of high/low)
                    pos = self.position
                    if (row.low <= pos.stop_loss) if pos.direction == 1 else (row.high >= pos.stop_loss):
                        closed.append(self._close_at(pos.stop_loss, int(row.open_time) + step, "stop_loss"))
                        self.persist()
                        return closed
                    pos.last_checked = int(row.open_time) + step
                    break
            if self.pending and self.pending.expires_at and ctx.now_ms >= self.pending.expires_at:
                self.cancel_pending("niet gevuld binnen de geldigheid")
            if not self.position:
                self.persist()
                return closed

        pos = self.position
        for row in rows:
            end = int(row.open_time) + step
            # skip candles already checked and candles that started before the entry
            if end <= max(pos.opened_at, pos.last_checked) or row.open_time < pos.opened_at:
                continue
            if self._check_levels(row.high, row.low, end, closed):
                return closed
            if end <= ctx.now_ms:          # only finished candles count as checked
                pos.last_checked = end
        if self._check_levels(ctx.price, ctx.price, ctx.now_ms, closed):
            return closed
        self._accrue_funding(ctx.now_ms)
        self.persist()
        return closed
